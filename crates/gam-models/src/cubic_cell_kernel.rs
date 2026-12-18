use gam_math::bivariate_normal::{BoundedProbability, bivariate_normal_interval_probability};
use gam_math::probability::{
    normal_cdf_and_pdf, normal_logcdf, signed_probit_logcdf_and_mills_ratio,
};
use gam_math::roundoff::{UNIT_ROUNDOFF, accumulation_growth};
use gam_math::special::{CertifiedGaussLegendreRule, gauss_legendre_certified, logaddexp};
use smallvec::{SmallVec, smallvec};

/// Typed errors raised by the de-nested cubic transport kernel.
///
/// Sibling families (`bernoulli_marginal_slope`, `survival_marginal_slope`,
/// `marginal_slope_shared`) currently consume the kernel's public surface via
/// `Result<_, String>`. To stay source-compatible, the kernel converts errors
/// to `String` at the boundary via `From<CubicCellKernelError> for String` and
/// keeps the public function signatures returning `Result<_, String>`.
/// `Display` is exact-byte-equivalent to the previous `format!(...)` strings.
#[derive(Clone, Debug)]
pub enum CubicCellKernelError {
    /// Interval probe / cell-bounds preconditions (ordered bounds, supported
    /// infinity patterns, positive finite width).
    InvalidInterval { reason: String },
    /// Cell-shape / branch-classification failure: tail cells not affine,
    /// finite cells with non-positive width, non-finite affine coefficients,
    /// non-affine cell with infinite bounds, leading-coefficient degeneracy
    /// in the moment recurrence, etc.
    InvalidCellShape { reason: String },
    /// The moment vector is shorter than the polynomial degree the leaf needs to evaluate.
    InsufficientMoments { reason: String },
}

gam_linalg::impl_reason_error_boilerplate! {
    CubicCellKernelError {
        InvalidInterval,
        InvalidCellShape,
        InsufficientMoments,
    }
}

impl CubicCellKernelError {
    #[inline]
    fn invalid_interval(reason: impl Into<String>) -> Self {
        CubicCellKernelError::InvalidInterval {
            reason: reason.into(),
        }
    }
    #[inline]
    fn invalid_cell_shape(reason: impl Into<String>) -> Self {
        CubicCellKernelError::InvalidCellShape {
            reason: reason.into(),
        }
    }
    #[inline]
    fn insufficient_moments(reason: impl Into<String>) -> Self {
        CubicCellKernelError::InsufficientMoments {
            reason: reason.into(),
        }
    }
}

// De-nested cubic transport kernel.
//
// This module implements the de-nested flexible-link/score-warp model
//
//   eta(z) = a + b*z + b*delta_h(z) + delta_w(a + b*z)
//
// where delta_h is the score warp and delta_w is the link deviation.
// This is not the literal nested composition L(a + b*H(z)); it is an
// additive-correction model around the affine core a + b*z.
//
// On each partition cell, both deviations are cubic polynomials, so eta is
// at most sextic in z and q(z) = 0.5*(z^2 + eta^2) is at most degree 12.
// The integral of exp(-q(z)) is evaluated by transporting from the affine
// anchor (c2=c3=0, where q is Gaussian and the integral reduces to BVN)
// to the target non-affine cell via the polynomial moment recurrence.
//
// The partition covers (-∞, +∞) with:
//   • two semi-infinite affine TAIL cells (outside all deviation support),
//   • finitely many interior cells (each a sextic microcell).
// Because tail cells have constant deviations (c2=c3=0), their bounds
// are parameter-independent, so no Leibniz boundary-motion corrections
// appear in the derivatives.
//
// Shared by bernoulli_marginal_slope and survival_marginal_slope families.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalSpanCubic {
    pub left: f64,
    pub right: f64,
    pub c0: f64,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
}

impl LocalSpanCubic {
    #[inline]
    pub fn evaluate(self, x: f64) -> f64 {
        let t = x - self.left;
        self.c0 + self.c1 * t + self.c2 * t * t + self.c3 * t * t * t
    }

    #[inline]
    pub fn first_derivative(self, x: f64) -> f64 {
        let t = x - self.left;
        self.c1 + 2.0 * self.c2 * t + 3.0 * self.c3 * t * t
    }

    #[inline]
    pub fn second_derivative(self, x: f64) -> f64 {
        let t = x - self.left;
        2.0 * self.c2 + 6.0 * self.c3 * t
    }
}

const INV_TWO_PI: f64 = 1.0 / std::f64::consts::TAU;

/// The largest Gauss–Legendre rule a cell is integrated with, and the one the GPU cubic-cell kernel
/// embeds.
pub const TERMINAL_GL_ORDER: usize = 384;

/// Nodes of a rule taken at a time. Every rule has a multiple of them.
const GL_LANES: usize = 4;

/// The Gauss–Legendre rule on `[-1, 1]` with `order` nodes, a multiple of [`GL_LANES`] up to
/// [`TERMINAL_GL_ORDER`], built once per process by gam-math's certified construction. Its node and
/// weight errors are the residual certificate's (about one ulp each), so the rule itself contributes
/// nothing above rounding; a hand-transcribed table carried weights 3.05e-12 relative off the true
/// rule (#3315).
fn gl_rule(order: usize) -> &'static CertifiedGaussLegendreRule {
    static RULES: [std::sync::OnceLock<CertifiedGaussLegendreRule>; TERMINAL_GL_ORDER / GL_LANES] =
        [const { std::sync::OnceLock::new() }; TERMINAL_GL_ORDER / GL_LANES];
    RULES[order / GL_LANES - 1].get_or_init(|| gauss_legendre_certified(order))
}

/// Terminal Gauss–Legendre nodes, for the GPU cubic-cell kernel
/// (`gpu_kernels/cubic_cell/kernel_src.rs`) to embed as `__constant__` device
/// memory. Linux-only because the kernel emitter is Linux-only.
#[cfg(target_os = "linux")]
pub fn gl_nodes_for_gpu_kernel() -> &'static [f64] {
    &gl_rule(TERMINAL_GL_ORDER).nodes
}
/// Companion weights to [`gl_nodes_for_gpu_kernel`].
#[cfg(target_os = "linux")]
pub fn gl_weights_for_gpu_kernel() -> &'static [f64] {
    &gl_rule(TERMINAL_GL_ORDER).weights
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactCellBranch {
    Affine,
    Quartic,
    Sextic,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenestedCubicCell {
    pub left: f64,
    pub right: f64,
    pub c0: f64,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
}

impl DenestedCubicCell {
    #[inline]
    pub fn eta(self, z: f64) -> f64 {
        self.c0 + self.c1 * z + self.c2 * z * z + self.c3 * z * z * z
    }

    #[inline]
    pub fn q(self, z: f64) -> f64 {
        let eta = self.eta(z);
        0.5 * (z * z + eta * eta)
    }

    /// The cell with its index negated, `η ↦ −η`. Its value is the
    /// complementary mass `∫φ(z)Φ(−η(z)) dz`, summed from positive terms, and
    /// its moments `∫zᵏ·e^{−q(z)} dz` are this cell's, since `q` is even in `η`.
    #[inline]
    pub fn negated(self) -> Self {
        Self {
            c0: -self.c0,
            c1: -self.c1,
            c2: -self.c2,
            c3: -self.c3,
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenestedPartitionCell {
    pub cell: DenestedCubicCell,
    pub score_span: LocalSpanCubic,
    pub link_span: LocalSpanCubic,
    /// Provenance of the cell's boundaries: a fixed z location (score break
    /// or ±∞ tail) or a link-knot crossing `z = (τ - a)/b`. Together with
    /// `(score_span, link_span)` this identifies the cell's two-parameter
    /// family in `(a, b)` across rows (see
    /// [`crate::cell_moment_family`]).
    pub left_edge: PartitionEdge,
    pub right_edge: PartitionEdge,
}

/// Provenance of one boundary of a denested partition cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PartitionEdge {
    /// A z location independent of the row scalars: a score-spline break,
    /// or ±∞ for tail cells.
    Fixed(f64),
    /// A link-knot crossing: the boundary sits at `z = (τ - a)/b` for the
    /// row's `(a, b)`.
    Crossing { tau: f64 },
}

impl PartitionEdge {
    /// The boundary's z location at the row scalars `(a, b)`.
    #[inline]
    pub(crate) fn z_at(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Fixed(z) => z,
            Self::Crossing { tau } => (tau - a) / b,
        }
    }
}

pub const CELL_MOMENT_INLINE_CAPACITY: usize = 10;

pub type CellMomentVec = SmallVec<[f64; CELL_MOMENT_INLINE_CAPACITY]>;

/// Moments a sum over a rule holds without allocating: through the degree the fourth derivative of a
/// flexible row reads.
const FLEX_MOMENT_CAPACITY: usize = 29;

#[derive(Clone, Debug, PartialEq)]
pub struct CellMomentState {
    pub branch: ExactCellBranch,
    pub value: f64,
    /// A bound on `value`'s absolute error at the cell's computed coefficients
    /// (gam#3216, from PR #3374). It scales with `value` however small that
    /// is, so a sum of cell values keeps its relative accuracy in a deep tail
    /// and a caller resolving a calibration there in log space can charge it.
    pub value_rounding: f64,
    pub moments: CellMomentVec,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CellDerivativeMomentState {
    pub branch: ExactCellBranch,
    pub moments: CellMomentVec,
}

/// Provenance-tagged breakpoint dedup: sorts ascending and merges equal
/// entries, but when a fixed score break and a link-knot
/// crossing coincide (the kink configuration), the surviving entry keeps
/// the `Fixed` tag — a deterministic choice; the z location is identical
/// either way.
fn dedup_sorted_tagged_breakpoints(points: &mut Vec<(f64, PartitionEdge)>) {
    points.sort_by(|lhs, rhs| {
        lhs.0
            .partial_cmp(&rhs.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    points.dedup_by(|lhs, rhs| {
        let coincide = lhs.0 == rhs.0;
        if coincide && matches!(lhs.1, PartitionEdge::Fixed(_)) {
            // `dedup_by` keeps `rhs` (the earlier element) — propagate the
            // Fixed tag onto the survivor.
            rhs.1 = lhs.1;
        }
        coincide
    });
}

/// A point inside the interval. An infinite side is entered by a step that rounding keeps.
#[inline]
pub fn interval_probe_point(left: f64, right: f64) -> Result<f64, String> {
    if !(left < right) {
        return Err(CubicCellKernelError::invalid_interval(format!(
            "interval probe requires ordered bounds, got [{left}, {right}]"
        ))
        .into());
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
        Err(CubicCellKernelError::invalid_interval(format!(
            "interval probe requires finite bounds or full infinities, got [{left}, {right}]"
        ))
        .into())
    }
}

#[inline]
pub fn cell_first_derivative_from_moments(
    derivative_coefficients: &[f64],
    moments: &[f64],
) -> Result<f64, String> {
    let value = moment_dot_with_coefficients(derivative_coefficients, moments, "first derivative")?;
    Ok(value * INV_TWO_PI)
}

#[inline]
fn moment_dot_with_coefficients(
    coefficients: &[f64],
    moments: &[f64],
    label: &str,
) -> Result<f64, String> {
    if coefficients.len() > moments.len() {
        return Err(CubicCellKernelError::insufficient_moments(format!(
            "insufficient reduced moments for {label}: need {}, have {}",
            coefficients.len(),
            moments.len()
        ))
        .into());
    }
    Ok(moment_dot_with_coefficients_unchecked(
        coefficients,
        moments,
    ))
}

/// Always inlined, so its `mul_add`s take the target features of the kernel copy that
/// calls it (#979).
#[inline(always)]
fn moment_dot_with_coefficients_unchecked(coefficients: &[f64], moments: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (idx, &coeff) in coefficients.iter().enumerate() {
        acc = coeff.mul_add(moments[idx], acc);
    }
    acc
}

#[inline]
pub fn global_cubic_from_local(span: LocalSpanCubic) -> (f64, f64, f64, f64) {
    let left = span.left;
    let q0 = span.c0 - span.c1 * left + span.c2 * left * left - span.c3 * left * left * left;
    let q1 = span.c1 - 2.0 * span.c2 * left + 3.0 * span.c3 * left * left;
    let q2 = span.c2 - 3.0 * span.c3 * left;
    let q3 = span.c3;
    (q0, q1, q2, q3)
}

/// Return the cubic polynomial coefficients (in `z`) of
/// `f(z) = link_span.evaluate(a + b*z)`.
///
/// `link_span.evaluate` is a cubic in its argument, so `f(z)` is also a cubic
/// in `z` and can be written exactly as
///
/// ```text
///     f(z) = d0 + d1·z + d2·z² + d3·z³
/// ```
///
/// where `(d0, d1, d2, d3)` are the values returned by this function. These
/// are **polynomial coefficients**, *not* derivatives of `f` at `z = 0`. The
/// relationship to Taylor derivatives is
///
/// ```text
///     d_k = f^(k)(0) / k!
/// ```
///
/// so `d0 = f(0)`, `d1 = f'(0)`, `d2 = ½·f''(0)`, `d3 = ⅙·f'''(0)`. Callers
/// such as [`denested_cell_coefficients`] and [`link_basis_cell_coefficients`]
/// rely on the polynomial-coefficient convention, since they propagate the
/// values directly as the `(c0, c1, c2, c3)` slots of a downstream polynomial
/// in `z`.
#[inline]
pub fn transformed_link_cubic(link_span: LocalSpanCubic, a: f64, b: f64) -> (f64, f64, f64, f64) {
    let shift = a - link_span.left;
    let d0 = link_span.c0
        + link_span.c1 * shift
        + link_span.c2 * shift * shift
        + link_span.c3 * shift * shift * shift;
    let d1 = b * (link_span.c1 + 2.0 * link_span.c2 * shift + 3.0 * link_span.c3 * shift * shift);
    let d2 = b * b * (link_span.c2 + 3.0 * link_span.c3 * shift);
    let d3 = link_span.c3 * b * b * b;
    (d0, d1, d2, d3)
}

#[inline]
pub fn denested_cell_coefficients(
    score_span: LocalSpanCubic,
    link_span: LocalSpanCubic,
    a: f64,
    b: f64,
) -> [f64; 4] {
    let (h0, h1, h2, h3) = global_cubic_from_local(score_span);
    let (d0, d1, d2, d3) = transformed_link_cubic(link_span, a, b);
    [a + b * h0 + d0, b + b * h1 + d1, b * h2 + d2, b * h3 + d3]
}

#[inline]
pub fn denested_cell_coefficient_partials(
    score_span: LocalSpanCubic,
    link_span: LocalSpanCubic,
    a: f64,
    b: f64,
) -> ([f64; 4], [f64; 4]) {
    let (h0, h1, h2, h3) = global_cubic_from_local(score_span);
    let shift = a - link_span.left;
    let alpha1 = link_span.c1;
    let alpha2 = link_span.c2;
    let alpha3 = link_span.c3;
    let dc_da = [
        1.0 + alpha1 + 2.0 * alpha2 * shift + 3.0 * alpha3 * shift * shift,
        b * (2.0 * alpha2 + 6.0 * alpha3 * shift),
        3.0 * alpha3 * b * b,
        0.0,
    ];
    let dc_db = [
        h0,
        1.0 + h1 + alpha1 + 2.0 * alpha2 * shift + 3.0 * alpha3 * shift * shift,
        h2 + 2.0 * b * (alpha2 + 3.0 * alpha3 * shift),
        h3 + 3.0 * alpha3 * b * b,
    ];
    (dc_da, dc_db)
}

#[inline]
fn link_cubic_second_partials(
    link_span: LocalSpanCubic,
    a: f64,
    b: f64,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let shift = a - link_span.left;
    let alpha2 = link_span.c2;
    let alpha3 = link_span.c3;
    let dc_daa = [
        2.0 * alpha2 + 6.0 * alpha3 * shift,
        6.0 * alpha3 * b,
        0.0,
        0.0,
    ];
    let dc_dab = [
        0.0,
        2.0 * alpha2 + 6.0 * alpha3 * shift,
        6.0 * alpha3 * b,
        0.0,
    ];
    let dc_dbb = [
        0.0,
        0.0,
        2.0 * (alpha2 + 3.0 * alpha3 * shift),
        6.0 * alpha3 * b,
    ];
    (dc_daa, dc_dab, dc_dbb)
}

#[inline]
pub fn denested_cell_second_partials(
    score_span: LocalSpanCubic,
    link_span: LocalSpanCubic,
    a: f64,
    b: f64,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let score_left = score_span.left;
    if !score_left.is_finite() {
        return ([f64::NAN; 4], [f64::NAN; 4], [f64::NAN; 4]);
    }
    link_cubic_second_partials(link_span, a, b)
}

#[inline]
fn link_cubic_third_partials(
    link_span: LocalSpanCubic,
) -> ([f64; 4], [f64; 4], [f64; 4], [f64; 4]) {
    let alpha3 = link_span.c3;
    (
        [6.0 * alpha3, 0.0, 0.0, 0.0],
        [0.0, 6.0 * alpha3, 0.0, 0.0],
        [0.0, 0.0, 6.0 * alpha3, 0.0],
        [0.0, 0.0, 0.0, 6.0 * alpha3],
    )
}

#[inline]
pub fn denested_cell_third_partials(
    link_span: LocalSpanCubic,
) -> ([f64; 4], [f64; 4], [f64; 4], [f64; 4]) {
    link_cubic_third_partials(link_span)
}

#[inline]
pub fn score_basis_cell_coefficients(score_basis_span: LocalSpanCubic, b: f64) -> [f64; 4] {
    let (h0, h1, h2, h3) = global_cubic_from_local(score_basis_span);
    [b * h0, b * h1, b * h2, b * h3]
}

#[inline]
pub fn link_basis_cell_coefficients(link_basis_span: LocalSpanCubic, a: f64, b: f64) -> [f64; 4] {
    let (d0, d1, d2, d3) = transformed_link_cubic(link_basis_span, a, b);
    [d0, d1, d2, d3]
}

#[inline]
pub fn link_basis_cell_coefficient_partials(
    link_basis_span: LocalSpanCubic,
    a: f64,
    b: f64,
) -> ([f64; 4], [f64; 4]) {
    let shift = a - link_basis_span.left;
    let alpha1 = link_basis_span.c1;
    let alpha2 = link_basis_span.c2;
    let alpha3 = link_basis_span.c3;
    let dc_da = [
        alpha1 + 2.0 * alpha2 * shift + 3.0 * alpha3 * shift * shift,
        b * (2.0 * alpha2 + 6.0 * alpha3 * shift),
        3.0 * alpha3 * b * b,
        0.0,
    ];
    let dc_db = [
        0.0,
        alpha1 + 2.0 * alpha2 * shift + 3.0 * alpha3 * shift * shift,
        2.0 * b * (alpha2 + 3.0 * alpha3 * shift),
        3.0 * alpha3 * b * b,
    ];
    (dc_da, dc_db)
}

/// Build a partition covering `(-∞, +∞)` with parameter-independent outer
/// bounds.  Interior cells use the same finite-cell polynomial algebra.
/// The two tail cells are guaranteed affine (c2=c3=0) because both
/// deviations saturate to constants outside their knot support.
///
/// The tail cells' score/link spans come from the same closures evaluated
/// at a representative point in the tail region — the closures must return
/// constant (c1=c2=c3=0) cubics for points outside support.
pub fn build_denested_partition_cells_with_tails<FS, FL>(
    a: f64,
    b: f64,
    score_breaks: &[f64],
    link_breaks: &[f64],
    mut score_span_at: FS,
    mut link_span_at: FL,
) -> Result<Vec<DenestedPartitionCell>, String>
where
    FS: FnMut(f64) -> Result<LocalSpanCubic, String>,
    FL: FnMut(f64) -> Result<LocalSpanCubic, String>,
{
    // Collect all INTERNAL split points (finite), each tagged with its
    // provenance: a fixed score break or a link-knot crossing. Provenance
    // identifies the cell's `(a, b)` family for the Chebyshev moment-family
    // layer; the z coordinates alone cannot distinguish the two kinds.
    let mut split_points: Vec<(f64, PartitionEdge)> = score_breaks
        .iter()
        .map(|&sigma| (sigma, PartitionEdge::Fixed(sigma)))
        .collect();
    if b != 0.0 {
        for &tau in link_breaks {
            let z = (tau - a) / b;
            if z.is_finite() {
                split_points.push((z, PartitionEdge::Crossing { tau }));
            }
        }
    }
    dedup_sorted_tagged_breakpoints(&mut split_points);

    let mut out = Vec::new();

    if split_points.is_empty() {
        let score_span = score_span_at(0.0)?;
        let link_span = link_span_at(a)?;
        let coeffs = denested_cell_coefficients(score_span, link_span, a, b);
        return Ok(vec![DenestedPartitionCell {
            cell: DenestedCubicCell {
                left: f64::NEG_INFINITY,
                right: f64::INFINITY,
                c0: coeffs[0],
                c1: coeffs[1],
                c2: 0.0,
                c3: 0.0,
            },
            score_span,
            link_span,
            left_edge: PartitionEdge::Fixed(f64::NEG_INFINITY),
            right_edge: PartitionEdge::Fixed(f64::INFINITY),
        }]);
    }

    // ── Left tail cell: (-∞, leftmost_split] ──
    let (leftmost, leftmost_edge) = split_points[0];
    // Evaluate spans at a point just left of the leftmost split.  The
    // closures return constant tail cubics for this region.
    let left_probe = interval_probe_point(f64::NEG_INFINITY, leftmost)?;
    let left_score_span = score_span_at(left_probe)?;
    let left_link_span = link_span_at(a + b * left_probe)?;
    let left_coeffs = denested_cell_coefficients(left_score_span, left_link_span, a, b);
    if left_coeffs[2] != 0.0 || left_coeffs[3] != 0.0 {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "left tail cell must be affine (deviations constant outside support), \
             got c2={:.3e}, c3={:.3e}",
            left_coeffs[2], left_coeffs[3]
        ))
        .into());
    }
    out.push(DenestedPartitionCell {
        cell: DenestedCubicCell {
            left: f64::NEG_INFINITY,
            right: leftmost,
            c0: left_coeffs[0],
            c1: left_coeffs[1],
            c2: 0.0,
            c3: 0.0,
        },
        score_span: left_score_span,
        link_span: left_link_span,
        left_edge: PartitionEdge::Fixed(f64::NEG_INFINITY),
        right_edge: leftmost_edge,
    });

    // ── Interior cells (all finite) ──
    for window in split_points.windows(2) {
        let (left, left_edge) = window[0];
        let (right, right_edge) = window[1];
        if !left.is_finite() || !right.is_finite() || right <= left {
            continue;
        }
        let mid = interval_probe_point(left, right)?;
        let score_span = score_span_at(mid)?;
        let link_span = link_span_at(a + b * mid)?;
        let coeffs = denested_cell_coefficients(score_span, link_span, a, b);
        out.push(DenestedPartitionCell {
            cell: DenestedCubicCell {
                left,
                right,
                c0: coeffs[0],
                c1: coeffs[1],
                c2: coeffs[2],
                c3: coeffs[3],
            },
            score_span,
            link_span,
            left_edge,
            right_edge,
        });
    }

    // ── Right tail cell: [rightmost_split, +∞) ──
    let (rightmost, rightmost_edge) = *split_points
        .last()
        .expect("split_points is non-empty here; the empty case returned at the guard above");
    let right_probe = interval_probe_point(rightmost, f64::INFINITY)?;
    let right_score_span = score_span_at(right_probe)?;
    let right_link_span = link_span_at(a + b * right_probe)?;
    let right_coeffs = denested_cell_coefficients(right_score_span, right_link_span, a, b);
    if right_coeffs[2] != 0.0 || right_coeffs[3] != 0.0 {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "right tail cell must be affine (deviations constant outside support), \
             got c2={:.3e}, c3={:.3e}",
            right_coeffs[2], right_coeffs[3]
        ))
        .into());
    }
    out.push(DenestedPartitionCell {
        cell: DenestedCubicCell {
            left: rightmost,
            right: f64::INFINITY,
            c0: right_coeffs[0],
            c1: right_coeffs[1],
            c2: 0.0,
            c3: 0.0,
        },
        score_span: right_score_span,
        link_span: right_link_span,
        left_edge: rightmost_edge,
        right_edge: PartitionEdge::Fixed(f64::INFINITY),
    });

    Ok(out)
}

#[inline]
pub fn branch_cell(cell: DenestedCubicCell) -> Result<ExactCellBranch, String> {
    validate_cell_inputs(cell)?;
    if !cell.left.is_finite() || !cell.right.is_finite() {
        if cell.c2 == 0.0 && cell.c3 == 0.0 {
            return Ok(ExactCellBranch::Affine);
        }
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "non-affine cells require finite bounds, got [{}, {}] with c2={:.6e}, c3={:.6e}",
            cell.left, cell.right, cell.c2, cell.c3
        ))
        .into());
    }
    if cell.right <= cell.left {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "finite cell must have left < right, got [{}, {}]",
            cell.left, cell.right
        ))
        .into());
    }
    // These are exact polynomial classes, not approximation bands. Numerical
    // conditioning is handled inside the evaluator without erasing terms.
    if cell.c2 == 0.0 && cell.c3 == 0.0 {
        Ok(ExactCellBranch::Affine)
    } else if cell.c3 == 0.0 {
        Ok(ExactCellBranch::Quartic)
    } else {
        Ok(ExactCellBranch::Sextic)
    }
}

fn exp_neg_half_square(x: f64) -> f64 {
    if x.is_infinite() {
        0.0
    } else {
        (-0.5 * x * x).exp()
    }
}

/// Zeroth truncated standard-normal moment `T_0(a, b) = ∫_a^b e^(−z²/2) dz
/// = √(2π)·(Φ(b) − Φ(a))`, evaluated without catastrophic cancellation in
/// either tail.
///
/// Writing `T_0 = √(π/2)·[erf(b/√2) − erf(a/√2)]`, the naive form collapses
/// to `0.0` whenever both endpoints lie in the *same* far tail: `erf`
/// saturates at the IEEE-754 values `±1.0` for `|x| ≳ 8.3·√2`, so the
/// difference of two saturated values is exactly zero even though the
/// integral is a strictly positive number well inside the f64 normal range
/// (e.g. `∫_{-12}^{-10} ≈ 1.9e-23`). The fix is to reduce the erf difference
/// to complementary tail probabilities — `erfc` is evaluated with a dedicated
/// tail series, *not* as `1 − erf` — and to pick, by the sign of the
/// endpoints, the algebraically-equivalent form whose terms do not cancel
/// against one another:
///
/// ```text
/// both ≥ 0 (upper tail):  erf(b/√2) − erf(a/√2) = erfc(a/√2) − erfc(b/√2)
/// both ≤ 0 (lower tail):  erf(b/√2) − erf(a/√2) = erfc(−b/√2) − erfc(−a/√2)
/// straddling zero:        erf(b/√2) − erf(a/√2)
///                        = erf(b/√2) + erf(−a/√2)       near the anchor
///                        = 2 − erfc(b/√2) − erfc(−a/√2) otherwise
/// ```
///
/// In each branch every `erfc` argument is `≥ 0`, so the terms are small
/// positive tail values, while narrow straddling intervals add two
/// non-negative `erf` masses measured outward from the anchor. That avoids
/// the `2 − erfc(b/√2) − erfc(−a/√2)` cancellation when both erfc terms round
/// to `1.0`, but keeps the erfc-tail form for ordinary/full-line straddling
/// intervals. No large quantities cancel and full f64 precision survives down
/// to the underflow boundary in either tail and around the affine anchor.
///
/// Uses `libm::erfc` (msun double-precision implementation, ≤ 1 ulp) rather
/// than `statrs::function::erf::erfc` (a 6-term rational approximation that
/// carries ~3·10⁻¹¹ relative error around `|x| ≈ 1/√2`). That
/// statrs error propagates directly into `T_0`, then through every higher
/// moment `T_n` (the recurrence `T_n = a^{n-1}e^{-a²/2} − b^{n-1}e^{-b²/2}
/// + (n-1)·T_{n-2}` walks `T_0` up two steps at a time), then through every
/// affine-cell moment via `affine_anchor_moment_vector` (whose `out[n]` is a
/// linear combination of `T_0..=T_n`), and is the dominant source of error
/// in the affine-cell branch of the cubic-cell substrate (CPU/GPU parity
/// reference for transformation-normal, bernoulli-marginal-slope, and the
/// BMS flex-row higher-derivative reuse path).
fn truncated_gaussian_zeroth_moment(a: f64, b: f64) -> f64 {
    let inv_sqrt2 = 1.0 / std::f64::consts::SQRT_2;
    let za = a * inv_sqrt2;
    let zb = b * inv_sqrt2;
    let erf_diff = if za >= 0.0 {
        libm::erfc(za) - libm::erfc(zb)
    } else if zb <= 0.0 {
        libm::erfc(-zb) - libm::erfc(-za)
    } else if zb <= 0.5 && -za <= 0.5 {
        // Near the affine anchor, erfc(zb) and erfc(-za) are both close to
        // one; subtracting them from 2.0 can round a tiny but representable
        // cell mass to zero. The equivalent erf sum adds small positive
        // quantities directly.
        libm::erf(zb) + libm::erf(-za)
    } else {
        2.0 - libm::erfc(zb) - libm::erfc(-za)
    };
    // √(2π)·½ = √(π/2).
    (std::f64::consts::PI / 2.0).sqrt() * erf_diff
}

/// Fill `out[0..=max_degree]` with the raw truncated standard-normal moments
///
/// ```text
/// T_n(a, b) = ∫_a^b z^n exp(-z²/2) dz
/// ```
///
/// using the integration-by-parts recurrence
///
/// ```text
/// T_0(a, b) = √(2π) (Φ(b) − Φ(a))
/// T_1(a, b) = exp(−a²/2) − exp(−b²/2)
/// T_n(a, b) = a^(n−1) e^{−a²/2} − b^(n−1) e^{−b²/2} + (n−1) T_{n−2}(a, b)
/// ```
///
/// Computed in one forward sweep so each call evaluates `erf` and
/// `exp(−x²/2)` exactly twice (once at `a`, once at `b`) regardless of the
/// requested degree. The naive form — calling `T_n` recursively for each
/// `n = 0..=max_degree` — re-evaluated `erf`/`exp` about `max_degree²/4`
/// times per affine cell, which dominated the wall time of the
/// transformation-normal and bernoulli-marginal-slope inner solves with
/// `max_degree = 64` (the transport order's required degree budget).
///
/// The sweep is forward-stable only where `T_n` grows like the recurrence's
/// homogeneous solution `(n−1)!!`, as it does on a semi-infinite interval. On a
/// finite interval inside the Gaussian bulk `T_n` shrinks instead and the
/// roundoff in `T_0` and `T_1` swamps it within about ten degrees, so
/// `affine_cell_moments` routes finite cells to quadrature and calls this only
/// for tails.
fn fill_truncated_gaussian_moments(a: f64, b: f64, out: &mut [f64]) {
    if out.is_empty() {
        return;
    }
    out[0] = truncated_gaussian_zeroth_moment(a, b);
    if out.len() == 1 {
        return;
    }
    let ea = exp_neg_half_square(a);
    let eb = exp_neg_half_square(b);
    out[1] = ea - eb;
    if out.len() == 2 {
        return;
    }
    let a_finite = a.is_finite();
    let b_finite = b.is_finite();
    // For n in 2..=max_degree we need a^{n-1} e^{-a²/2} (resp. b). Carry the
    // running powers a^{n-1}, b^{n-1} forward by a single multiply per step.
    // Infinite endpoints contribute 0 (the integrand decays at the rate of
    // exp(−x²/2)), matching the prior `is_infinite` branch in the recursive
    // implementation; we still update the running power so the iteration
    // stays branchless when both endpoints are finite.
    let mut a_pow_n_minus_1 = a; // a^1, used at n = 2
    let mut b_pow_n_minus_1 = b;
    for n in 2..out.len() {
        let boundary = |x: f64, finite: bool, power: f64, exponential: f64| {
            if !finite {
                0.0
            } else if exponential < f64::MIN_POSITIVE {
                // Form the product in log space when its exponential alone
                // loses precision or vanishes. x^(n-1) can restore a
                // representable boundary term, and at huge finite x this
                // avoids the indeterminate product infinity * zero.
                let magnitude =
                    (((n - 1) as f64) * x.abs().ln() - 0.5 * x * x).exp();
                if x < 0.0 && (n - 1) % 2 == 1 { -magnitude } else { magnitude }
            } else {
                power * exponential
            }
        };
        let left = boundary(a, a_finite, a_pow_n_minus_1, ea);
        let right = boundary(b, b_finite, b_pow_n_minus_1, eb);
        out[n] = left - right + (n as f64 - 1.0) * out[n - 2];
        a_pow_n_minus_1 *= a;
        b_pow_n_minus_1 *= b;
    }
}

/// Stack-array bound for `affine_anchor_moment_vector_into`. Public callers
/// use up to ~24 (largest is the bernoulli-margslope outer-step degree-21
/// reduction); 64 leaves comfortable headroom without growing the per-call
/// stack footprint meaningfully.
const MAX_AFFINE_ANCHOR_DEGREE: usize = 64;

pub fn affine_anchor_moment_vector(
    alpha: f64,
    beta: f64,
    left: f64,
    right: f64,
    max_degree: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; max_degree + 1];
    affine_anchor_moment_vector_into(alpha, beta, left, right, max_degree, &mut out);
    out
}

fn affine_anchor_moment_vector_into(
    alpha: f64,
    beta: f64,
    left: f64,
    right: f64,
    max_degree: usize,
    out: &mut [f64],
) {
    assert_eq!(out.len(), max_degree + 1);
    let s = beta.hypot(1.0);
    let alpha_over_s = alpha / s;
    let mu = -alpha_over_s * (beta / s);
    let y_left = if left.is_infinite() {
        if left.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        s * (left - mu)
    };
    let y_right = if right.is_infinite() {
        if right.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        s * (right - mu)
    };
    let anchor = exp_neg_half_square(alpha_over_s) / s;
    let tiny_anchor = anchor < f64::MIN_POSITIVE;
    let inv_s = 1.0 / s;
    // A small anchor can multiply a large polynomial moment into a perfectly
    // representable result. Normalize the affine polynomial before summing,
    // then combine its scale with the anchor in log space on this stratum.
    let moment_scale = if tiny_anchor { mu.abs().max(inv_s) } else { 1.0 };
    let log_anchor = if tiny_anchor {
        -0.5 * alpha_over_s * alpha_over_s - s.ln()
    } else {
        0.0
    };
    let log_moment_scale = if tiny_anchor { moment_scale.ln() } else { 0.0 };
    let scaled_mu = mu / moment_scale;
    let scaled_inv_s = inv_s / moment_scale;
    assert!(
        max_degree <= MAX_AFFINE_ANCHOR_DEGREE,
        "affine_anchor_moment_vector max_degree {} exceeds compile-time bound {}",
        max_degree,
        MAX_AFFINE_ANCHOR_DEGREE
    );
    let mut t = [0.0_f64; MAX_AFFINE_ANCHOR_DEGREE + 1];
    fill_truncated_gaussian_moments(y_left, y_right, &mut t[..=max_degree]);
    // Build mu^k and s^{-k} tables once. The inner sum is the binomial
    // expansion of the affine change-of-variables, and computing the
    // binomial coefficient via Pascal's row recurrence + carrying mu/s
    // powers eliminates the per-(n, k) `powi` and binomial calls that
    // otherwise dominated the inner loop at large `max_degree`.
    let mut mu_pow = [1.0_f64; MAX_AFFINE_ANCHOR_DEGREE + 1];
    for k in 1..=max_degree {
        mu_pow[k] = mu_pow[k - 1] * scaled_mu;
    }
    let mut inv_s_pow = [1.0_f64; MAX_AFFINE_ANCHOR_DEGREE + 1];
    for k in 1..=max_degree {
        inv_s_pow[k] = inv_s_pow[k - 1] * scaled_inv_s;
    }
    out.fill(0.0);
    for n in 0..=max_degree {
        let mut acc = 0.0;
        // C(n, k+1) = C(n, k) · (n − k) / (k + 1).
        let mut binom = 1.0;
        for k in 0..=n {
            let term = binom * mu_pow[n - k] * inv_s_pow[k];
            acc = term.mul_add(t[k], acc);
            if k < n {
                binom = binom * (n - k) as f64 / (k + 1) as f64;
            }
        }
        out[n] = if tiny_anchor && acc != 0.0 {
            (log_anchor + n as f64 * log_moment_scale + acc.abs().ln()).exp().copysign(acc)
        } else {
            anchor * acc
        };
    }
}

fn affine_value_from_moment_primitive(
    alpha: f64,
    beta: f64,
    left: f64,
    right: f64,
) -> Result<BoundedProbability, String> {
    // Exact formula via bivariate normal CDF.
    //
    // V(α,β,l,r) = ∫_l^r Φ(α+βz)φ(z)dz
    //            = P(U ≤ α+βZ, l ≤ Z ≤ r)    where U,Z iid N(0,1)
    //            = Φ₂(h, r; ρ) − Φ₂(h, l; ρ)
    //
    // with h = α/√(1+β²) and ρ = −β/√(1+β²).
    //
    // The one owner, gam_math::bivariate_normal, carries a derived error
    // contract over every correlation. That includes the steep-slope limit
    // |β| → ∞, where ρ → ∓1 and a fixed-order rule loses digits.
    let s = beta.hypot(1.0);
    let h = alpha / s;
    let rho = -beta / s;
    bivariate_normal_interval_probability(h, left, right, rho).map_err(String::from)
}

fn validate_cell_inputs(cell: DenestedCubicCell) -> Result<(), String> {
    for (name, value) in [
        ("c0", cell.c0),
        ("c1", cell.c1),
        ("c2", cell.c2),
        ("c3", cell.c3),
    ] {
        if !value.is_finite() {
            return Err(CubicCellKernelError::invalid_cell_shape(format!(
                "cell coefficient {name} must be finite, got {value}"
            ))
            .into());
        }
    }
    if cell.left.is_nan() || cell.right.is_nan() || cell.left >= cell.right {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "cell bounds must satisfy left < right without NaN, got [{}, {}]",
            cell.left, cell.right
        ))
        .into());
    }
    Ok(())
}

fn validate_affine_cell_inputs(cell: DenestedCubicCell, max_degree: usize) -> Result<(), String> {
    validate_cell_inputs(cell)?;
    if cell.c2 != 0.0 || cell.c3 != 0.0 {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "affine cell requires c2=c3=0 exactly, got c2={:.6e}, c3={:.6e}",
            cell.c2, cell.c3
        ))
        .into());
    }
    if max_degree > MAX_AFFINE_ANCHOR_DEGREE {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "affine cell moment degree {max_degree} exceeds supported maximum {MAX_AFFINE_ANCHOR_DEGREE}"
        ))
        .into());
    }
    Ok(())
}

/// Evaluate an affine cell (c2=c3=0): the value from the bivariate-normal closed
/// form, the moments from `affine_cell_moments`.
pub(crate) fn evaluate_affine_cell_state(
    cell: DenestedCubicCell,
    max_degree: usize,
) -> Result<CellMomentState, String> {
    validate_affine_cell_inputs(cell, max_degree)?;
    let value = affine_value_from_moment_primitive(cell.c0, cell.c1, cell.left, cell.right)?;
    Ok(CellMomentState {
        branch: ExactCellBranch::Affine,
        value: value.value,
        value_rounding: value.rounding,
        moments: affine_cell_moments(cell, max_degree),
    })
}

fn evaluate_affine_cell_derivative_state(
    cell: DenestedCubicCell,
    max_degree: usize,
) -> Result<CellDerivativeMomentState, String> {
    validate_affine_cell_inputs(cell, max_degree)?;
    Ok(CellDerivativeMomentState {
        branch: ExactCellBranch::Affine,
        moments: affine_cell_moments(cell, max_degree),
    })
}

/// The moment vector of a validated affine cell: the affine anchor on a
/// semi-infinite interval, the Gauss–Legendre rule of [`finite_cell_order`] on a finite one.
///
/// The anchor's `T_n` recurrence amplifies the roundoff in `T_0` and `T_1` like
/// `(n−1)!!`. On a semi-infinite interval `T_n` grows at that same rate, so no
/// precision is lost; on a finite interval inside the Gaussian bulk `T_n` shrinks
/// instead. On the cell `[−0.3, 0.2]`, `η = 0.4 − 0.7z`, the anchor's relative
/// error was 2.0e-2 at degree 15 and 8.3e4 at degree 21,
/// degrees the BMS row Hessians read. A finite affine cell is an ordinary instance
/// of the rule's integrand `zᵏ·e^{−½(z² + η²)}`. It arises where a deviation
/// runtime splits the line at knots and a span is locally linear, and those rows
/// already evaluate their curved cells by the same rule. Rigid rows have no
/// split points, so their single whole-line cell keeps the anchor.
fn affine_cell_moments(cell: DenestedCubicCell, max_degree: usize) -> CellMomentVec {
    if cell.left.is_finite() && cell.right.is_finite() {
        finite_cell_moments(cell, max_degree)
    } else {
        affine_anchor_moment_vector(cell.c0, cell.c1, cell.left, cell.right, max_degree).into()
    }
}

/// The moments `∫ zᵏ·e^{−q(z)} dz`, `k ≤ max_degree`, of a finite cell by `rule`.
fn finite_cell_moments_by_rule(
    cell: DenestedCubicCell,
    max_degree: usize,
    rule: &CertifiedGaussLegendreRule,
) -> CellMomentVec {
    use wide::f64x4;
    let lanes = |values: &[f64]| f64x4::from([values[0], values[1], values[2], values[3]]);
    let [c0, c1, c2, c3] = [cell.c0, cell.c1, cell.c2, cell.c3].map(f64x4::splat);
    let half_width = 0.5 * (cell.right - cell.left);
    let (center_lanes, half_width_lanes) =
        (f64x4::splat(0.5 * (cell.left + cell.right)), f64x4::splat(half_width));
    let mut sums: SmallVec<[f64x4; FLEX_MOMENT_CAPACITY]> = smallvec![f64x4::ZERO; max_degree + 1];
    let nodes = rule.nodes.chunks_exact(GL_LANES);
    for (node, weight) in nodes.zip(rule.weights.chunks_exact(GL_LANES)) {
        let z = center_lanes + half_width_lanes * lanes(node);
        let eta = ((c3 * z + c2) * z + c1) * z + c0;
        let mut term = lanes(weight) * (f64x4::splat(-0.5) * (z * z + eta * eta)).exp();
        for sum in &mut sums {
            *sum += term;
            term *= z;
        }
    }
    sums.iter().map(|sum| sum.reduce_add() * half_width).collect()
}

/// The probability `∫ φ(z)·Φ(η(z)) dz` of a finite cell by `rule`.
fn finite_cell_value_by_rule(cell: DenestedCubicCell, rule: &CertifiedGaussLegendreRule) -> f64 {
    let center = 0.5 * (cell.left + cell.right);
    let half_width = 0.5 * (cell.right - cell.left);
    let terms = rule.nodes.iter().zip(&rule.weights).map(|(node, weight)| {
        let z = center + half_width * node;
        weight * (-0.5 * z * z).exp() * normal_cdf_and_pdf(cell.eta(z)).0
    });
    terms.sum::<f64>() * half_width / std::f64::consts::TAU.sqrt()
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
/// **The integrand on the ellipse.** Write `w` for `e^{−η²/2}` or `Φ`. Both satisfy
/// `|w(s + iy)| ≤ e^{y²/2}·w(s)`: for `Φ` because it integrates `φ` along a horizontal line. With
/// `x = Re z` and `T_k` a bound on `|η⁽ᵏ⁾|/k!` over `|x − c| ≤ X`, Taylor's formula at `x` gives
/// `|Re η(z) − η(x)| ≤ S = Y²T₂ + Y⁴T₄` and `|Im η(z)| ≤ I = YT₁ + Y³T₃ + Y⁵T₅` for an index of degree
/// five at most. Let `H = T₀ + S` bound `|Re η|`. As `|(log w)′(s)| ≤ |s| + 1`,
/// `|f(z)| ≤ |z|ᵏ·F(x)·exp(½Y² + ½I² + (H + 1)S)` with `F(x) = e^{−x²/2}·w(η(x))`.
/// Beyond an edge of the cell `F` grows by at most `exp(g·Δ + ½Δ²·max(0, 2(H + 1)T₂ − 1))`,
/// `Δ = X − h`, where `g ≥ 0` bounds the slope of `log F` outward at that edge, because
/// `(log F)″ ≤ −1 + 2(H + 1)T₂`: `log w` is concave. At the edge itself `(log Φ)′(s)` lies between
/// `max(0, −s)` and `max(0, −s) + 1`.
///
/// **The integral from below.** The maximum of `F` on the cell has at least `h` of it on one side, and
/// `|(log F)′| ≤ Λ = |c| + X + (H + 1)T₁`, so `∫F ≥ max F·h/(1 + hΛ)`.
///
/// Every `ρ` gives a sufficient count. The radii go down from the one that suits a narrow cell, and
/// the search ends where the count grows again.
fn finite_cell_order<const TERMS: usize>(
    [left, right]: [f64; 2],
    index: &[f64; TERMS],
    max_degree: usize,
) -> usize {
    const RADII: [f64; 7] = [16.0, 8.0, 4.0, 2.0, 1.5, 1.25, 1.125];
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
    let farthest = center.abs() + half_width;
    let nearest = (center.abs() - half_width).max(0.0);
    let scale = farthest.min(nearest.max(1.0));
    let mut fewest = f64::INFINITY;
    for radius in RADII {
        let inverse = 1.0 / radius;
        let (reach, rise) =
            (0.5 * half_width * (radius + inverse), 0.5 * half_width * (radius - inverse));
        let taylor = shifted_polynomial(sizes, reach);
        let bound = |k: usize| taylor.get(k).copied().unwrap_or(0.0);
        let square = rise * rise;
        let shift = square * (bound(2) + square * bound(4));
        let imaginary = rise * (bound(1) + square * (bound(3) + square * bound(5)));
        let steepest = bound(0) + shift + 1.0;
        let beyond = reach - half_width;
        let growth = 0.5 * (square + imaginary * imaginary) + steepest * shift
            + beyond * (edge_slope + 0.5 * beyond * (2.0 * steepest * bound(2) - 1.0).max(0.0))
            + max_degree as f64 * ((center.abs() + reach + rise) / scale).ln();
        let share = 1.0 + half_width * (center.abs() + reach + steepest * bound(1));
        let constant = 64.0 / 15.0 * share / (UNIT_ROUNDOFF * (1.0 - inverse * inverse));
        let nodes = (constant.ln() + growth) / (2.0 * radius.ln());
        if nodes < fewest {
            fewest = nodes;
        } else if fewest < f64::INFINITY {
            break;
        }
    }
    if fewest < TERMINAL_GL_ORDER as f64 {
        (fewest as usize / GL_LANES + 1) * GL_LANES
    } else {
        TERMINAL_GL_ORDER
    }
}

/// Remove only tails whose entire moment contribution rounds to zero in f64.
/// For z >= R > sqrt(k), log(z^k exp(-z²/2)) is concave, so its tangent at R
/// bounds the tail integral by R^k exp(-R²/2)/(R-k/R). With R >= 1 this also
/// bounds every lower absolute moment. The factor two covers both tails.
/// Since exp(-eta²/2) <= 1, this is independent of the cell coefficients.
///
/// This keeps remote link-knot crossings from dilating a quadrature rule until
/// all its nodes miss the Gaussian mass. The original mathematical cell and
/// moving-edge geometry remain unchanged; only unrepresentable integration
/// tails are removed from the numerical rule's interval.
fn representable_non_affine_interval(
    mut cell: DenestedCubicCell,
    max_degree: usize,
) -> Option<DenestedCubicCell> {
    let radius = (max_degree as f64 + 1.0).sqrt();
    if cell.left >= -radius && cell.right <= radius {
        return Some(cell);
    }
    let radius = gaussian_moment_underflow_radius(max_degree);
    cell.left = cell.left.max(-radius);
    cell.right = cell.right.min(radius);
    (cell.left < cell.right).then_some(cell)
}

/// Gaussian envelope radius beyond which the sum of both absolute moment
/// tails, through `max_degree`, rounds to zero in f64. Shared with CUDA source
/// emission so CPU and device quadrature use the same numerical interval.
pub fn gaussian_moment_underflow_radius(max_degree: usize) -> f64 {
    let degree = max_degree as f64;
    let mut radius = (degree + 1.0).sqrt();
    let zero_rounding_log = f64::from_bits(1).ln() - std::f64::consts::LN_2;
    loop {
        let tail_bound_log =
            degree * radius.ln() - 0.5 * radius * radius - (radius - degree / radius).ln()
                + std::f64::consts::LN_2;
        if tail_bound_log < zero_rounding_log {
            break;
        }
        radius *= 2.0;
    }
    radius
}

/// A finite cell clipped to where its moments are representable, with its rule, or `None` where
/// nothing is left of it.
fn finite_cell_rule(
    cell: DenestedCubicCell,
    max_degree: usize,
) -> Option<(DenestedCubicCell, &'static CertifiedGaussLegendreRule)> {
    let window = representable_non_affine_interval(cell, max_degree)?;
    let index = [window.c0, window.c1, window.c2, window.c3];
    let order = finite_cell_order([window.left, window.right], &index, max_degree);
    Some((window, gl_rule(order)))
}

/// The moments of a finite cell.
fn finite_cell_moments(cell: DenestedCubicCell, max_degree: usize) -> CellMomentVec {
    match finite_cell_rule(cell, max_degree) {
        Some((window, rule)) => finite_cell_moments_by_rule(window, max_degree, rule),
        None => smallvec![0.0; max_degree + 1],
    }
}

/// Rounded operations in one node term of a curved cell's value beyond its accumulation: the node map
/// (2), the cubic (6), `exp` (1), `Φ` ([`NORMAL_CDF_RELATIVE_ERROR`], under 9), the two products (2),
/// `half_width` and `√τ` (2), and the unit roundoff the rule itself may be off by (1).
///
/// [`NORMAL_CDF_RELATIVE_ERROR`]: gam_math::probability::NORMAL_CDF_RELATIVE_ERROR
pub const NON_AFFINE_VALUE_TERM_OPERATIONS: usize = 23;

fn evaluate_non_affine_cell_state(
    cell: DenestedCubicCell,
    branch: ExactCellBranch,
    max_degree: usize,
) -> Result<CellMomentState, String> {
    let (value, order, moments) = match finite_cell_rule(cell, max_degree) {
        Some((window, rule)) => (
            finite_cell_value_by_rule(window, rule),
            rule.nodes.len(),
            finite_cell_moments_by_rule(window, max_degree, rule),
        ),
        None => (0.0, 0, smallvec![0.0; max_degree + 1]),
    };
    // Every node term `w·exp(−z²/2)·Φ(η)` is non-negative and formed to a few ulps of itself, so the
    // sum keeps the value's relative accuracy: Wilkinson's `γ` over the nodes and those operations
    // bounds it (gam#3216).
    let value_rounding = accumulation_growth(order + NON_AFFINE_VALUE_TERM_OPERATIONS) * value;
    Ok(CellMomentState { branch, value, value_rounding, moments })
}

fn evaluate_non_affine_cell_derivative_state(
    cell: DenestedCubicCell,
    branch: ExactCellBranch,
    max_degree: usize,
) -> Result<CellDerivativeMomentState, String> {
    Ok(CellDerivativeMomentState { branch, moments: finite_cell_moments(cell, max_degree) })
}

/// A cell's value `∫φ(z)Φ(η(z)) dz` as a quadrature held in log units
/// (gam#4504). Visits `(z_j, log ω_j)` for the nodes of the Gauss–Legendre
/// rule of [`finite_cell_order`] on a window `[l, r]` of the cell, with
/// `log ω_j = log(w_j·(r − l)/2) − ½log τ − z_j²/2`, so the value is
/// `Σ_j ω_j·Φ(η(z_j))` and each derivative channel is the same node sum
/// against `φ(η)` (a moment contraction `Σ_k ∂c_k·M_k/τ` is that same sum,
/// taken on this rule). No weight, value or moment is formed in linear
/// probability, so a cell below `f64::MIN_POSITIVE` keeps its logarithm and
/// its ratios; the caller sums the nodes by log-sum-exp.
///
/// `cell` is the cell whose value is wanted, negated on the survival side,
/// because the window follows its integrand. Returns the log of a bound on
/// the mass outside the window (`−∞` when the window is the whole cell),
/// which the caller charges to the tail's rounding.
///
/// * An affine cell, finite or semi-infinite, is windowed by
///   `affine_log_window`: its log integrand is concave, and the window is
///   the super-level set that drops at most one unit roundoff of the cell's
///   value. This form sums positive node terms, so it has no orthant
///   difference to lose where the value underflows.
/// * A curved cell is finite. Its window is the cell clipped to the radius the
///   linear value clips to, [`gaussian_moment_underflow_radius`]. Beyond
///   that radius `φ(z)Φ(η) ≤ φ(z)`, so the dropped mass is at most `2Φ(−R)`.
pub fn visit_cell_log_quadrature(
    cell: DenestedCubicCell,
    visit: impl FnMut(f64, f64),
) -> Result<f64, String> {
    // The calibration's second derivative reads the moments through degree nine.
    let index = [cell.c0, cell.c1, cell.c2, cell.c3];
    visit_polynomial_log_quadrature([cell.left, cell.right], index, 9, visit)
}

/// [`visit_cell_log_quadrature`] of the cell on `[left, right]` whose index is `Σ_k c_k·zᵏ`, of
/// degree five at most, with the moments through `max_degree` as exact as its value.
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
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "a cell needs finite coefficients on an interval, and finite ends unless it is affine; \
             got [{left}, {right}] with {index:?}"
        ))
        .into());
    }
    let (left, right, log_dropped) = if affine {
        affine_log_window(DenestedCubicCell {
            left,
            right,
            c0: index[0],
            c1: index[1],
            c2: 0.0,
            c3: 0.0,
        })?
    } else {
        let radius = gaussian_moment_underflow_radius(max_degree);
        let (inner_left, inner_right) = (left.max(-radius), right.min(radius));
        let log_dropped = if inner_left > left || inner_right < right {
            std::f64::consts::LN_2 + normal_logcdf(-radius)
        } else {
            f64::NEG_INFINITY
        };
        (inner_left, inner_right, log_dropped)
    };
    if !(left < right) {
        return Ok(log_dropped);
    }
    let center = 0.5 * (left + right);
    let half_width = 0.5 * (right - left);
    let log_scale = half_width.ln() - 0.5 * std::f64::consts::TAU.ln();
    let rule = gl_rule(finite_cell_order([left, right], &index, max_degree));
    for (&node, &weight) in rule.nodes.iter().zip(&rule.weights) {
        let z = center + half_width * node;
        visit(z, weight.ln() + log_scale - 0.5 * z * z);
    }
    Ok(log_dropped)
}

/// The quadrature window `(l, r, log dropped)` of an affine cell in log units
/// (gam#4504).
///
/// The cell's integrand is `e^{g(z)}/√τ` with
/// `g(z) = −z²/2 + log Φ(c0 + c1·z)`. `log Φ` is concave with second
/// derivative in `(−1, 0)`, so `−κ < g″ < −1` with `κ = 1 + c1²`, and `g′` is
/// strictly decreasing. Let `ẑ` be the maximizer of `g` on the cell
/// ([`affine_log_peak`]).
///
/// * Lower bound. Stepping `t ≤ δ` into the cell from `ẑ`,
///   `g ≥ g(ẑ) − |g′(ẑ)|·t − κt²/2`. With `δ = min(w, 1/(|g′(ẑ)| + √κ))` and
///   `w` the cell's width on the wider side of `ẑ`, that is at least
///   `g(ẑ) − 3/2`, so the value is at least `δ·e^{g(ẑ) − 3/2}/√τ`.
/// * Upper bound on what the window drops. Past an edge `e` where `g(e) ≤ ℓ`,
///   `g′` points back toward `ẑ` and `g″ < −1`, so `g ≤ g(e) − t²/2`. The mass
///   beyond `e` is then at most `e^{g(e)}/2`, and both sides together are at
///   most `e^ℓ`.
///
/// With the level `ℓ = g(ẑ) − L` and
/// `L = −log u − log δ + 3/2 + ½log τ`, the dropped mass is at most `u` times
/// the value. The returned bound is the computed `e^{g(e)}/2` at each clipped
/// edge, not this worst case.
fn affine_log_window(cell: DenestedCubicCell) -> Result<(f64, f64, f64), String> {
    let log_integrand = |z: f64| {
        let (log_cdf, mills) = signed_probit_logcdf_and_mills_ratio(cell.c0 + cell.c1 * z);
        (log_cdf - 0.5 * z * z, cell.c1 * mills - z)
    };
    let peak = affine_log_peak(cell, |z| log_integrand(z).1);
    let (log_peak, slope) = log_integrand(peak);
    if !(log_peak.is_finite() && slope.is_finite()) {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "affine cell [{}, {}] with c0={:.6e}, c1={:.6e} has no finite log integrand at its \
             maximizer z={peak:e}: log value {log_peak:e}, slope {slope:e}",
            cell.left, cell.right, cell.c0, cell.c1
        ))
        .into());
    }
    let curvature = 1.0 + cell.c1 * cell.c1;
    let inward_width = (peak - cell.left).max(cell.right - peak);
    let step = inward_width.min(1.0 / (slope.abs() + curvature.sqrt()));
    let depth = -UNIT_ROUNDOFF.ln() - step.ln() + 1.5 + 0.5 * std::f64::consts::TAU.ln();
    let level = log_peak - depth;
    let log_value = |z: f64| log_integrand(z).0;
    let (left, left_dropped) = affine_log_window_edge(cell.left, peak, -1.0, level, log_value);
    let (right, right_dropped) = affine_log_window_edge(cell.right, peak, 1.0, level, log_value);
    Ok((left, right, logaddexp(left_dropped, right_dropped)))
}

/// The maximizer of the concave `g` on the cell from its strictly decreasing
/// slope `g′`: the cell edge where `g′` keeps one sign on the whole cell, else
/// the root of `g′` bracketed by doubling steps from the finite probe nearest
/// zero and bisected to adjacent floats. The doubling ends because
/// `g″ < −1` makes `|g′|` fall by at least the step.
fn affine_log_peak(cell: DenestedCubicCell, slope: impl Fn(f64) -> f64) -> f64 {
    let probe = 0.0_f64.clamp(cell.left, cell.right);
    let at_probe = slope(probe);
    if at_probe == 0.0 {
        return probe;
    }
    let direction = if at_probe > 0.0 { 1.0 } else { -1.0 };
    let edge = if at_probe > 0.0 { cell.right } else { cell.left };
    let mut inner = probe;
    let mut step = 1.0;
    let mut outer = loop {
        let candidate = probe + direction * step;
        if edge.is_finite() && (candidate - edge) * direction >= 0.0 {
            if slope(edge) * direction >= 0.0 {
                return edge;
            }
            break edge;
        }
        if !(slope(candidate) * direction > 0.0) {
            break candidate;
        }
        inner = candidate;
        step *= 2.0;
    };
    loop {
        let mid = inner + 0.5 * (outer - inner);
        if mid == inner || mid == outer {
            return inner;
        }
        if slope(mid) * direction > 0.0 {
            inner = mid;
        } else {
            outer = mid;
        }
    }
}

/// One edge of [`affine_log_window`] on the side `direction` of `peak`: the
/// cell's own edge where `g` is still at or above `level` there, dropping
/// nothing; otherwise the crossing of `level`, bracketed by doubling steps
/// (which end because `g ≤ g(ẑ) − t²/2` outward) and bisected to adjacent
/// floats, returned as the outer float of the pair, with the log of the mass
/// it drops, `g(e) − log 2`.
fn affine_log_window_edge(
    cell_edge: f64,
    peak: f64,
    direction: f64,
    level: f64,
    log_value: impl Fn(f64) -> f64,
) -> (f64, f64) {
    if cell_edge.is_finite() && log_value(cell_edge) >= level {
        return (cell_edge, f64::NEG_INFINITY);
    }
    let mut inner = peak;
    let mut step = 1.0;
    let mut outer = loop {
        let candidate = peak + direction * step;
        if cell_edge.is_finite() && (candidate - cell_edge) * direction >= 0.0 {
            break cell_edge;
        }
        if !(log_value(candidate) >= level) {
            break candidate;
        }
        inner = candidate;
        step *= 2.0;
    };
    loop {
        let mid = inner + 0.5 * (outer - inner);
        if mid == inner || mid == outer {
            break;
        }
        if log_value(mid) >= level {
            inner = mid;
        } else {
            outer = mid;
        }
    }
    (outer, log_value(outer) - std::f64::consts::LN_2)
}

/// The value and the moments of a de-nested cubic cell: an affine cell from the closed-form anchor
/// where it is semi-infinite, every finite cell's moments and a curved cell's value from one
/// Gauss–Legendre rule whose node count the cell itself fixes.
pub fn evaluate_cell_moments(
    cell: DenestedCubicCell,
    max_degree: usize,
) -> Result<CellMomentState, String> {
    evaluate_cell_state_dispatched(
        cell,
        max_degree,
        evaluate_affine_cell_state,
        evaluate_non_affine_cell_state,
    )
}

/// Evaluate only the moment vector needed by derivative contractions.
///
/// This deliberately does not compute the cell probability value
/// `∫ φ(z) Φ(η(z)) dz`. Derivative contractions consume
/// `∫ z^k exp(-q(z)) dz` moments only, so keeping the value out of the return
/// type prevents this cheaper evaluator from satisfying value-bearing calls.
pub fn evaluate_cell_derivative_moments_uncached(
    cell: DenestedCubicCell,
    max_degree: usize,
) -> Result<CellDerivativeMomentState, String> {
    evaluate_cell_state_dispatched(
        cell,
        max_degree,
        evaluate_affine_cell_derivative_state,
        evaluate_non_affine_cell_derivative_state,
    )
}

/// Shared branch dispatch for the value-bearing and derivative-only cell
/// evaluators. Both walk the same decision tree (semi-infinite tail → must
/// be affine; finite cell → branch-by-coefficients with the sextic
/// degenerate-lowering path), differing only in which pair of
/// `(affine, non_affine)` evaluator helpers to delegate to.  The two helpers
/// are passed as `fn` pointers so the dispatch monomorphizes per `S` and
/// keeps the existing pre-condition errors / unreachable branch handling
/// in lockstep across both evaluators.
fn evaluate_cell_state_dispatched<S>(
    cell: DenestedCubicCell,
    max_degree: usize,
    affine: fn(DenestedCubicCell, usize) -> Result<S, String>,
    non_affine: fn(DenestedCubicCell, ExactCellBranch, usize) -> Result<S, String>,
) -> Result<S, String> {
    validate_cell_inputs(cell)?;
    let left_inf = !cell.left.is_finite();
    let right_inf = !cell.right.is_finite();
    if left_inf || right_inf {
        // Semi-infinite tail cells must be affine: the deviation saturates
        // to a constant outside support, so c2=c3=0.  Both the BVN CDF
        // and the truncated-Gaussian moment vector handle infinite bounds.
        if cell.c2 != 0.0 || cell.c3 != 0.0 {
            return Err(CubicCellKernelError::invalid_cell_shape(format!(
                "semi-infinite cell [{}, {}] must be affine (c2=c3=0), got c2={:.3e}, c3={:.3e}",
                cell.left, cell.right, cell.c2, cell.c3
            ))
            .into());
        }
        return affine(cell, max_degree);
    }
    if cell.right <= cell.left {
        return Err(CubicCellKernelError::invalid_cell_shape(format!(
            "finite cell must have left < right, got [{}, {}]",
            cell.left, cell.right
        ))
        .into());
    }
    let branch = branch_cell(cell)?;
    if branch == ExactCellBranch::Affine {
        return affine(cell, max_degree);
    }
    non_affine(cell, branch, max_degree)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_math::probability::{normal_cdf, normal_pdf};

    /// #3315: the terminal rung is the certified 384-point rule, not a
    /// transcribed table. Its certificate bounds every node within a few ulps
    /// of the true root and every weight within a few ulps relative of the
    /// true weight (the transcribed table's weights were 3.05e-12 relative
    /// off), and it integrates `z^{2k}` exactly through the rule's degree
    /// `2·384 − 1` to that same rounding level.
    #[test]
    fn terminal_rule_is_the_certified_gauss_legendre_rule_3315() {
        let rule = gl_rule(TERMINAL_GL_ORDER);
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

    #[inline]
    pub(super) fn polynomial_value(coefficients: &[f64], z: f64) -> f64 {
        coefficients
            .iter()
            .rev()
            .fold(0.0, |acc, &coeff| acc * z + coeff)
    }

    // The link-basis cell coefficient `transformed_link_cubic(span, a, b)` is, in
    // each of its four output components, a polynomial of TOTAL degree exactly 3 in
    // (a, b):
    //   d0 = c0 + c1·s + c2·s² + c3·s³            (s = a − left; deg 3 in a)
    //   d1 = b·(c1 + 2c2·s + 3c3·s²)              (a²·b → total deg 3)
    //   d2 = b²·(c2 + 3c3·s)                       (a·b² → total deg 3)
    //   d3 = c3·b³                                 (b³  → total deg 3)
    // Therefore EVERY 4th-order total (a,b)-partial (∂⁴/∂aⁱ∂b^{4−i}) is identically
    // zero, while the 3rd-order partials (∂³/∂aⁱ∂b^{3−i}) are the highest nonzero
    // ones. This is the exact algebraic fact the bidirectional flex jet relies on:
    // a "second mixed derivative of a third-a-partial" slot, etc., demands a 4th
    // total (a,b)-partial and must be hard-zero — substituting a (nonzero) 3rd
    // partial there is a bug. This test certifies BOTH facts by central FD so the
    // hard-coded `0.0` fixes are provably correct and provably necessary.
    #[test]
    fn link_basis_cell_fourth_ab_partials_vanish_third_are_nonzero() {
        let span = LocalSpanCubic {
            left: -0.4,
            right: 1.6,
            c0: 0.37,
            c1: -0.81,
            c2: 0.53,
            c3: -0.29,
        };
        let a0 = 0.23_f64;
        let b0 = 0.61_f64;
        let h = 1e-2_f64;

        // Generic central-difference stencils per derivative order.
        let stencil = |order: usize| -> &'static [(i64, f64)] {
            match order {
                0 => &[(0, 1.0)],
                1 => &[(-1, -0.5), (1, 0.5)],
                2 => &[(-1, 1.0), (0, -2.0), (1, 1.0)],
                3 => &[(-2, -0.5), (-1, 1.0), (1, -1.0), (2, 0.5)],
                4 => &[(-2, 1.0), (-1, -4.0), (0, 6.0), (1, -4.0), (2, 1.0)],
                _ => &[(0, 1.0)],
            }
        };
        // FD of component `k` of the cell coefficient: ∂^{na+nb}/∂a^{na}∂b^{nb}.
        let fd = |k: usize, na: usize, nb: usize| -> f64 {
            let mut acc = 0.0;
            for &(ia, wa) in stencil(na) {
                for &(ib, wb) in stencil(nb) {
                    let a = a0 + (ia as f64) * h;
                    let b = b0 + (ib as f64) * h;
                    acc += wa * wb * link_basis_cell_coefficients(span, a, b)[k];
                }
            }
            acc / h.powi((na + nb) as i32)
        };

        let (p3_aaa, p3_aab, p3_abb, p3_bbb) = link_cubic_third_partials(span);

        // (1) The analytic 3rd partials match FD (within FD truncation) — and at
        // least one is appreciably nonzero, so these are real signal that a wrong
        // slot would inject.
        let mut max_third = 0.0_f64;
        for k in 0..4 {
            for (label, (na, nb), analytic) in [
                ("aaa", (3usize, 0usize), p3_aaa[k]),
                ("aab", (2, 1), p3_aab[k]),
                ("abb", (1, 2), p3_abb[k]),
                ("bbb", (0, 3), p3_bbb[k]),
            ] {
                let got = fd(k, na, nb);
                assert!(
                    (got - analytic).abs() <= 1e-4 + 1e-3 * analytic.abs(),
                    "3rd partial {label}[{k}] analytic {analytic:+.6e} vs FD {got:+.6e}"
                );
                max_third = max_third.max(analytic.abs());
            }
        }
        assert!(
            max_third > 1e-1,
            "expected an appreciable nonzero 3rd (a,b)-partial; max |analytic| = {max_third:.3e}"
        );

        // (2) EVERY 4th-order total (a,b)-partial vanishes (degree-3 polynomial),
        // certifying that the hard-coded `0.0` in the bidirectional d12 slots is the
        // mathematically required value, not an approximation.
        for k in 0..4 {
            for (na, nb) in [(4usize, 0usize), (3, 1), (2, 2), (1, 3), (0, 4)] {
                let got = fd(k, na, nb);
                assert!(
                    got.abs() <= 1e-2,
                    "4th (a,b)-partial ∂^{na}_a∂^{nb}_b of cell coeff[{k}] must vanish, FD = {got:+.6e}"
                );
            }
        }
    }

    #[test]
    fn non_affine_cell_state_grid_matches_public_cell_moments_reference() {
        let cells = [
            DenestedCubicCell {
                left: -1.25,
                right: -0.2,
                c0: -0.35,
                c1: 0.85,
                c2: 0.04,
                c3: -0.015,
            },
            DenestedCubicCell {
                left: -0.2,
                right: 0.55,
                c0: 0.12,
                c1: -0.65,
                c2: -0.025,
                c3: 0.02,
            },
            DenestedCubicCell {
                left: 0.55,
                right: 1.6,
                c0: 0.42,
                c1: 0.35,
                c2: 0.018,
                c3: 0.012,
            },
        ];
        for cell in cells {
            let branch = branch_cell(cell).expect("branch");
            assert_ne!(branch, ExactCellBranch::Affine);
            for max_degree in [0usize, 2, 4, 9, 16] {
                let direct = evaluate_non_affine_cell_state(cell, branch, max_degree)
                    .expect("direct non-affine transport");
                let public = evaluate_cell_moments(cell, max_degree).expect("public evaluator");
                assert_eq!(direct.branch, public.branch);
                assert_eq!(direct.moments.len(), public.moments.len());
                let value_scale = direct.value.abs().max(public.value.abs()).max(1.0);
                assert!(
                    (direct.value - public.value).abs() <= 1e-10 * value_scale,
                    "value mismatch for {cell:?} degree {max_degree}: direct={} public={}",
                    direct.value,
                    public.value
                );
                for (degree, (lhs, rhs)) in
                    direct.moments.iter().zip(public.moments.iter()).enumerate()
                {
                    let scale = lhs.abs().max(rhs.abs()).max(1.0);
                    assert!(
                        (lhs - rhs).abs() <= 1e-10 * scale,
                        "moment {degree} mismatch for {cell:?} degree {max_degree}: {lhs} vs {rhs}"
                    );
                }
            }
        }
    }

    #[test]
    fn non_affine_cell_state_reference_grid_matches_public_moments() {
        let c0s = [-0.4, 0.0, 0.35];
        let c1s = [-0.8, 0.25, 1.1];
        let c2s = [-0.12, 0.08];
        let c3s = [-0.04, 0.03];
        let intervals = [(-1.25, -0.2), (-0.5, 0.75), (0.1, 1.4)];
        let degrees = [3usize, 6, 9, 12];

        for &c0 in &c0s {
            for &c1 in &c1s {
                for &c2 in &c2s {
                    for &c3 in &c3s {
                        for &(left, right) in &intervals {
                            let cell = DenestedCubicCell {
                                left,
                                right,
                                c0,
                                c1,
                                c2,
                                c3,
                            };
                            let branch = branch_cell(cell).expect("branch");
                            assert_ne!(branch, ExactCellBranch::Affine);
                            for &degree in &degrees {
                                let direct = evaluate_non_affine_cell_state(cell, branch, degree)
                                    .expect("direct non-affine state");
                                let public = evaluate_cell_moments(cell, degree)
                                    .expect("public non-affine state");
                                assert_eq!(direct.branch, public.branch);
                                let value_scale =
                                    direct.value.abs().max(public.value.abs()).max(1.0);
                                assert!(
                                    (direct.value - public.value).abs() / value_scale <= 1.0e-15,
                                    "value mismatch for {cell:?}, degree {degree}: direct={:.17e}, public={:.17e}",
                                    direct.value,
                                    public.value
                                );
                                assert_eq!(direct.moments.len(), public.moments.len());
                                for (idx, (&a, &b)) in
                                    direct.moments.iter().zip(public.moments.iter()).enumerate()
                                {
                                    let scale = a.abs().max(b.abs()).max(1.0);
                                    assert!(
                                        (a - b).abs() / scale <= 1.0e-15,
                                        "moment {idx} mismatch for {cell:?}, degree {degree}: direct={a:.17e}, public={b:.17e}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn simpson_integral<F>(left: f64, right: f64, steps: usize, f: F) -> f64
    where
        F: Fn(f64) -> f64,
    {
        let n = if steps.is_multiple_of(2) {
            steps
        } else {
            steps + 1
        };
        let h = (right - left) / n as f64;
        let mut acc = f(left) + f(right);
        for k in 1..n {
            let x = left + h * k as f64;
            let w = if k % 2 == 0 { 2.0 } else { 4.0 };
            acc += w * f(x);
        }
        acc * h / 3.0
    }

    #[test]
    fn global_transform_preserves_local_span_polynomial() {
        let span = LocalSpanCubic {
            left: -1.2,
            right: 0.8,
            c0: 0.3,
            c1: -0.25,
            c2: 0.11,
            c3: -0.04,
        };
        let (g0, g1, g2, g3) = global_cubic_from_local(span);
        for &x in &[-1.2, -0.7, -0.1, 0.4, 0.8] {
            let local = span.evaluate(x);
            let global = g0 + g1 * x + g2 * x * x + g3 * x * x * x;
            assert!((local - global).abs() < 1e-12);
        }
    }

    #[test]
    fn evaluate_affine_cell_state_matches_numeric_integrals() {
        let cell = DenestedCubicCell {
            left: -0.9,
            right: 0.8,
            c0: 0.15,
            c1: -0.35,
            c2: 0.0,
            c3: 0.0,
        };
        let state = evaluate_affine_cell_state(cell, 6).expect("affine cell");
        let value_numeric = simpson_integral(cell.left, cell.right, 4000, |z| {
            normal_cdf(cell.eta(z)) * normal_pdf(z)
        });
        assert_eq!(state.branch, ExactCellBranch::Affine);
        assert!((state.value - value_numeric).abs() < 1e-9);
        for degree in 0..=6 {
            let target = simpson_integral(cell.left, cell.right, 4000, |z| {
                z.powi(degree as i32) * (-cell.q(z)).exp()
            });
            assert!((state.moments[degree] - target).abs() < 1e-9);
        }
    }

    /// #932: an affine cell's moments must equal the integrals they define through
    /// degree 34, the highest moment the order-five flex base-moment jet reads, on
    /// a narrow cell inside the Gaussian bulk, a narrow off-centre cell and a wide
    /// cell. The anchor's upward recurrence
    /// `T_n = a^{n−1}e^{−a²/2} − b^{n−1}e^{−b²/2} + (n−1)·T_{n−2}` amplifies the
    /// roundoff in `T_0` and `T_1` like `(n−1)!!`, while `T_n` on a finite interval
    /// shrinks relative to it. On `narrow_bulk` it reached relative error 2.0e-2 at
    /// degree 15 and 2.1e20 at degree 34, which is why finite
    /// affine cells take the quadrature rule. The Simpson reference with
    /// 20 000 panels carries a truncation error below 1e-11 relative on these
    /// cells, far under the 1e-8 bar. Every cell is measured and printed before any
    /// assertion.
    #[test]
    fn affine_anchor_moments_match_quadrature_through_degree_34_932() {
        let cells = [
            (
                "narrow_bulk",
                DenestedCubicCell {
                    left: -0.3,
                    right: 0.2,
                    c0: 0.4,
                    c1: -0.7,
                    c2: 0.0,
                    c3: 0.0,
                },
            ),
            (
                "narrow_offset",
                DenestedCubicCell {
                    left: 1.1,
                    right: 1.6,
                    c0: -0.2,
                    c1: 0.5,
                    c2: 0.0,
                    c3: 0.0,
                },
            ),
            (
                "wide",
                DenestedCubicCell {
                    left: -2.5,
                    right: 3.0,
                    c0: 0.1,
                    c1: 1.3,
                    c2: 0.0,
                    c3: 0.0,
                },
            ),
        ];
        let measured: Vec<(&str, Vec<f64>)> = cells
            .into_iter()
            .map(|(label, cell)| {
                let state = evaluate_affine_cell_state(cell, 34).expect("affine cell");
                let relative_errors: Vec<f64> = (0..=34)
                    .map(|degree| {
                        let target = simpson_integral(cell.left, cell.right, 20_000, |z| {
                            z.powi(degree as i32) * (-cell.q(z)).exp()
                        });
                        (state.moments[degree] - target).abs() / target.abs()
                    })
                    .collect();
                eprintln!(
                    "AFFINE-ANCHOR-932 {label} relative_error_by_degree={}",
                    relative_errors
                        .iter()
                        .map(|error| format!("{error:.1e}"))
                        .collect::<Vec<_>>()
                        .join(",")
                );
                (label, relative_errors)
            })
            .collect();
        for (label, relative_errors) in &measured {
            for (degree, error) in relative_errors.iter().enumerate() {
                assert!(
                    *error <= 1e-8,
                    "{label}: affine cell moment {degree} is off by {error:.3e} relative"
                );
            }
        }
    }

    /// #932: `affine_cell_moments` keeps the anchor on semi-infinite and whole-line
    /// cells. There `T_n` either grows at the `(n−1)!!` rate the upward recurrence
    /// amplifies roundoff by, or is dominated by the boundary term
    /// `a^{n−1}e^{−a²/2}`, so no precision should be lost.
    /// `affine_anchor_moments_match_quadrature_through_degree_34_932` measures only
    /// finite cells. This measures the cells the anchor still serves, through
    /// degree 34: a right tail from inside the bulk, a far right tail at 8, a left
    /// tail and the whole line. The Simpson reference integrates the cell clipped to
    /// `[−40, 40]`: past `|z| = 40` the integrand is below `40^34·e^{−800}`, which
    /// underflows to zero, so the clip drops nothing representable. On the far tail
    /// the integrand decays on a scale near 1/9, and 80 000 panels put the Simpson
    /// error near 1e-12 relative, under the 1e-8 bar. Every cell is measured and
    /// printed before any assertion.
    #[test]
    fn affine_anchor_tail_moments_match_quadrature_through_degree_34_932() {
        let cells = [
            (
                "right_tail_bulk",
                DenestedCubicCell {
                    left: -0.3,
                    right: f64::INFINITY,
                    c0: 0.4,
                    c1: -0.7,
                    c2: 0.0,
                    c3: 0.0,
                },
            ),
            (
                "right_tail_far",
                DenestedCubicCell {
                    left: 8.0,
                    right: f64::INFINITY,
                    c0: -0.2,
                    c1: 0.5,
                    c2: 0.0,
                    c3: 0.0,
                },
            ),
            (
                "left_tail_bulk",
                DenestedCubicCell {
                    left: f64::NEG_INFINITY,
                    right: 0.2,
                    c0: 0.1,
                    c1: 1.3,
                    c2: 0.0,
                    c3: 0.0,
                },
            ),
            (
                "whole_line",
                DenestedCubicCell {
                    left: f64::NEG_INFINITY,
                    right: f64::INFINITY,
                    c0: 0.3,
                    c1: -0.4,
                    c2: 0.0,
                    c3: 0.0,
                },
            ),
        ];
        let measured: Vec<(&str, Vec<f64>)> = cells
            .into_iter()
            .map(|(label, cell)| {
                let state = evaluate_affine_cell_state(cell, 34).expect("affine tail cell");
                let lower = cell.left.max(-40.0);
                let upper = cell.right.min(40.0);
                let relative_errors: Vec<f64> = (0..=34)
                    .map(|degree| {
                        let target = simpson_integral(lower, upper, 80_000, |z| {
                            z.powi(degree as i32) * (-cell.q(z)).exp()
                        });
                        (state.moments[degree] - target).abs() / target.abs()
                    })
                    .collect();
                eprintln!(
                    "AFFINE-TAIL-932 {label} relative_error_by_degree={}",
                    relative_errors
                        .iter()
                        .map(|error| format!("{error:.1e}"))
                        .collect::<Vec<_>>()
                        .join(",")
                );
                (label, relative_errors)
            })
            .collect();
        for (label, relative_errors) in &measured {
            for (degree, error) in relative_errors.iter().enumerate() {
                assert!(
                    *error <= 1e-8,
                    "{label}: affine tail moment {degree} is off by {error:.3e} relative"
                );
            }
        }
    }

    /// #2293 regression at the exact failure boundary: the affine primitive
    /// must propagate a BVN-domain error instead of substituting the plausible
    /// probability `0.0`. This calls the private primitive directly so the
    /// public cell validator below cannot intercept the malformed state first;
    /// restoring `unwrap_or(0.0)` would make these cases return `Ok(0.0)` and
    /// fail this test.
    #[test]
    fn affine_value_primitive_propagates_bvn_errors_2293() {
        for (case, result) in [
            (
                "non-finite standardized threshold",
                affine_value_from_moment_primitive(f64::NAN, -0.35, -0.9, 0.8),
            ),
            (
                "non-finite integration bound",
                affine_value_from_moment_primitive(0.15, -0.35, f64::NAN, 0.8),
            ),
        ] {
            let error = result.expect_err(case);
            assert!(!error.is_empty(), "{case} must retain its BVN diagnostic");
        }
    }

    /// Public evaluators must reject malformed cells at their validation
    /// boundary. This is intentionally separate from
    /// `affine_value_primitive_propagates_bvn_errors_2293`, which bypasses that
    /// boundary to pin the internal `Result` propagation itself.
    #[test]
    fn affine_cell_errors_are_never_substituted_with_probability_zero_2293() {
        let base = DenestedCubicCell {
            left: -0.9,
            right: 0.8,
            c0: 0.15,
            c1: -0.35,
            c2: 0.0,
            c3: 0.0,
        };
        for (field, invalid) in [
            ("c0", f64::NAN),
            ("c0", f64::INFINITY),
            ("c1", f64::NEG_INFINITY),
            ("c2", f64::NAN),
            ("c3", f64::INFINITY),
        ] {
            let cell = match field {
                "c0" => DenestedCubicCell {
                    c0: invalid,
                    ..base
                },
                "c1" => DenestedCubicCell {
                    c1: invalid,
                    ..base
                },
                "c2" => DenestedCubicCell {
                    c2: invalid,
                    ..base
                },
                "c3" => DenestedCubicCell {
                    c3: invalid,
                    ..base
                },
                _ => unreachable!(),
            };
            assert!(evaluate_affine_cell_state(cell, 3).is_err());
            assert!(evaluate_cell_moments(cell, 3).is_err());
        }
        for cell in [
            DenestedCubicCell {
                left: f64::NAN,
                ..base
            },
            DenestedCubicCell {
                right: f64::NAN,
                ..base
            },
            DenestedCubicCell {
                left: 1.0,
                right: 0.0,
                ..base
            },
        ] {
            assert!(evaluate_affine_cell_state(cell, 3).is_err());
            assert!(evaluate_cell_moments(cell, 3).is_err());
        }
    }

    #[test]
    fn semi_infinite_cells_require_structurally_affine_coefficients_2293() {
        let tiny_curvature = 5.0e-11;
        for cell in [
            DenestedCubicCell {
                left: f64::NEG_INFINITY,
                right: 0.5,
                c0: 0.2,
                c1: -0.1,
                c2: tiny_curvature,
                c3: 0.0,
            },
            DenestedCubicCell {
                left: -0.5,
                right: f64::INFINITY,
                c0: 0.2,
                c1: -0.1,
                c2: 0.0,
                c3: -tiny_curvature,
            },
        ] {
            assert!(branch_cell(cell).is_err());
            assert!(evaluate_cell_moments(cell, 3).is_err());
        }
    }

    #[test]
    fn large_affine_anchor_cannot_hide_finite_cell_curvature_2321() {
        let cell = DenestedCubicCell {
            left: -1.0,
            right: 1.0,
            c0: 1.0e8,
            c1: -2.0e7,
            c2: -7.895_512e-3,
            c3: -2.973_499e-3,
        };

        assert_eq!(branch_cell(cell).unwrap(), ExactCellBranch::Sextic);
        assert_ne!(
            evaluate_cell_moments(cell, 9).unwrap().branch,
            ExactCellBranch::Affine
        );
    }

    #[test]
    fn affine_cell_value_matches_zero_moment_derivative() {
        let cell = DenestedCubicCell {
            left: -1.1,
            right: 0.7,
            c0: 0.23,
            c1: -0.41,
            c2: 0.0,
            c3: 0.0,
        };
        let h = 1e-6;
        let plus = evaluate_affine_cell_state(
            DenestedCubicCell {
                c0: cell.c0 + h,
                ..cell
            },
            0,
        )
        .expect("affine plus");
        let minus = evaluate_affine_cell_state(
            DenestedCubicCell {
                c0: cell.c0 - h,
                ..cell
            },
            0,
        )
        .expect("affine minus");
        let center = evaluate_affine_cell_state(cell, 0).expect("affine center");
        let d_value = (plus.value - minus.value) / (2.0 * h);
        let target = INV_TWO_PI * center.moments[0];
        assert!((d_value - target).abs() < 1e-8);
    }

    #[test]
    fn coefficient_partials_match_exact_span_derivatives() {
        let score_span = LocalSpanCubic {
            left: -0.75,
            right: 0.25,
            c0: 0.08,
            c1: -0.03,
            c2: 0.02,
            c3: -0.01,
        };
        let link_span = LocalSpanCubic {
            left: -0.6,
            right: 0.9,
            c0: -0.05,
            c1: 0.04,
            c2: -0.02,
            c3: 0.015,
        };
        let a = 0.3;
        let b = -0.7;
        let (dc_da, dc_db) = denested_cell_coefficient_partials(score_span, link_span, a, b);
        for &z in &[-0.75, -0.4, -0.1, 0.2] {
            let u = a + b * z;
            let eta_a = 1.0 + link_span.first_derivative(u);
            let eta_b = z + score_span.evaluate(z) + z * link_span.first_derivative(u);
            assert!((polynomial_value(&dc_da, z) - eta_a).abs() < 1e-12);
            assert!((polynomial_value(&dc_db, z) - eta_b).abs() < 1e-12);
        }
    }

    #[test]
    fn second_coefficient_partials_match_exact_span_derivatives() {
        let score_span = LocalSpanCubic {
            left: -0.75,
            right: 0.25,
            c0: 0.08,
            c1: -0.03,
            c2: 0.02,
            c3: -0.01,
        };
        let link_span = LocalSpanCubic {
            left: -0.6,
            right: 0.9,
            c0: -0.05,
            c1: 0.04,
            c2: -0.02,
            c3: 0.015,
        };
        let a = 0.3;
        let b = -0.7;
        let second_partials = denested_cell_second_partials(score_span, link_span, a, b);
        let dc_daa = second_partials.0;
        let dc_dab = second_partials.1;
        let dc_dbb = second_partials.2;
        for &z in &[-0.75, -0.4, -0.1, 0.2] {
            let u = a + b * z;
            let eta_aa = link_span.second_derivative(u);
            let eta_ab = z * link_span.second_derivative(u);
            let eta_bb = z * z * link_span.second_derivative(u);
            assert!((polynomial_value(&dc_daa, z) - eta_aa).abs() < 1e-12);
            assert!((polynomial_value(&dc_dab, z) - eta_ab).abs() < 1e-12);
            assert!((polynomial_value(&dc_dbb, z) - eta_bb).abs() < 1e-12);
        }
    }

    #[test]
    fn score_and_link_basis_cell_coefficients_match_direct_construction() {
        let score_basis_span = LocalSpanCubic {
            left: -0.7,
            right: 0.4,
            c0: 0.2,
            c1: -0.04,
            c2: 0.03,
            c3: -0.01,
        };
        let link_basis_span = LocalSpanCubic {
            left: -0.5,
            right: 1.1,
            c0: -0.03,
            c1: 0.05,
            c2: -0.02,
            c3: 0.01,
        };
        let a = 0.25;
        let b = -0.8;
        let score_coeffs = score_basis_cell_coefficients(score_basis_span, b);
        let link_coeffs = link_basis_cell_coefficients(link_basis_span, a, b);
        for &z in &[-0.7, -0.1, 0.2, 0.4] {
            let score_poly = polynomial_value(&score_coeffs, z);
            let link_poly = polynomial_value(&link_coeffs, z);
            assert!((score_poly - b * score_basis_span.evaluate(z)).abs() < 1e-12);
            assert!((link_poly - link_basis_span.evaluate(a + b * z)).abs() < 1e-12);
        }
    }

    #[test]
    fn link_basis_partials_match_exact_span_derivatives() {
        let link_basis_span = LocalSpanCubic {
            left: -0.5,
            right: 1.1,
            c0: -0.03,
            c1: 0.05,
            c2: -0.02,
            c3: 0.01,
        };
        let a = 0.25;
        let b = -0.8;
        let (dc_da, dc_db) = link_basis_cell_coefficient_partials(link_basis_span, a, b);
        let (dc_daa, dc_dab, dc_dbb) = link_cubic_second_partials(link_basis_span, a, b);
        for &z in &[-0.6, -0.2, 0.15, 0.5] {
            let u = a + b * z;
            let eta_a = link_basis_span.first_derivative(u);
            let eta_b = z * link_basis_span.first_derivative(u);
            let eta_aa = link_basis_span.second_derivative(u);
            let eta_ab = z * link_basis_span.second_derivative(u);
            let eta_bb = z * z * link_basis_span.second_derivative(u);
            assert!((polynomial_value(&dc_da, z) - eta_a).abs() < 1e-12);
            assert!((polynomial_value(&dc_db, z) - eta_b).abs() < 1e-12);
            assert!((polynomial_value(&dc_daa, z) - eta_aa).abs() < 1e-12);
            assert!((polynomial_value(&dc_dab, z) - eta_ab).abs() < 1e-12);
            assert!((polynomial_value(&dc_dbb, z) - eta_bb).abs() < 1e-12);
        }
    }

    #[test]
    fn denested_third_partials_match_exact_span_derivatives() {
        let link_span = LocalSpanCubic {
            left: -0.6,
            right: 0.9,
            c0: -0.05,
            c1: 0.04,
            c2: -0.02,
            c3: 0.015,
        };
        let (dc_daaa, dc_daab, dc_dabb, dc_dbbb) = denested_cell_third_partials(link_span);
        let link_third = 6.0 * link_span.c3;
        for &z in &[-0.75, -0.4, -0.1, 0.2] {
            let eta_aaa = link_third;
            let eta_aab = z * link_third;
            let eta_abb = z * z * link_third;
            let eta_bbb = z * z * z * link_third;
            assert!((polynomial_value(&dc_daaa, z) - eta_aaa).abs() < 1e-12);
            assert!((polynomial_value(&dc_daab, z) - eta_aab).abs() < 1e-12);
            assert!((polynomial_value(&dc_dabb, z) - eta_abb).abs() < 1e-12);
            assert!((polynomial_value(&dc_dbbb, z) - eta_bbb).abs() < 1e-12);
        }
    }

    #[test]
    fn link_basis_third_partials_match_exact_span_derivatives() {
        let link_basis_span = LocalSpanCubic {
            left: -0.5,
            right: 1.1,
            c0: -0.03,
            c1: 0.05,
            c2: -0.02,
            c3: 0.01,
        };
        let (dc_daaa, dc_daab, dc_dabb, dc_dbbb) = link_cubic_third_partials(link_basis_span);
        let link_third = 6.0 * link_basis_span.c3;
        for &z in &[-0.6, -0.2, 0.15, 0.5] {
            let eta_aaa = link_third;
            let eta_aab = z * link_third;
            let eta_abb = z * z * link_third;
            let eta_bbb = z * z * z * link_third;
            assert!((polynomial_value(&dc_daaa, z) - eta_aaa).abs() < 1e-12);
            assert!((polynomial_value(&dc_daab, z) - eta_aab).abs() < 1e-12);
            assert!((polynomial_value(&dc_dabb, z) - eta_abb).abs() < 1e-12);
            assert!((polynomial_value(&dc_dbbb, z) - eta_bbb).abs() < 1e-12);
        }
    }

    #[test]
    fn branch_selection_uses_exact_polynomial_degree() {
        let affine = DenestedCubicCell {
            left: -1.0,
            right: 1.0,
            c0: 0.1,
            c1: -0.4,
            c2: 0.0,
            c3: 0.0,
        };
        let quartic = DenestedCubicCell {
            c2: 2e-4,
            c3: 0.0,
            ..affine
        };
        let sextic = DenestedCubicCell {
            c2: 2e-4,
            c3: -1e-13,
            ..affine
        };
        assert_eq!(branch_cell(affine).unwrap(), ExactCellBranch::Affine);
        assert_eq!(branch_cell(quartic).unwrap(), ExactCellBranch::Quartic);
        assert_eq!(branch_cell(sextic).unwrap(), ExactCellBranch::Sextic);
    }

    #[test]
    fn affine_anchor_moments_match_whole_line_closed_forms() {
        let out = affine_anchor_moment_vector(0.0, 0.0, f64::NEG_INFINITY, f64::INFINITY, 4);
        // `affine_anchor_moment_vector` returns the RAW substrate moments
        // `T_n = ∫ z^n exp(-½z²) dz` (the cubic-cell `∫ z^n exp(-q) dz`
        // convention that every production consumer and the GPU parity path
        // share; the `1/√(2π)` is folded in downstream via `INV_TWO_PI`). At
        // the affine identity the anchor is the *unnormalized* standard normal,
        // so M0 = M2 = √(2π) and M1 = 0 — the normalized {1, 0, 1} moments
        // scaled by the whole-line mass √(2π).
        let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
        assert!((out[0] - sqrt_2pi).abs() < 1e-12);
        assert!(out[1].abs() < 1e-12);
        assert!((out[2] - sqrt_2pi).abs() < 1e-12);
    }

    #[test]
    fn affine_anchor_moments_match_shifted_gaussian_whole_line() {
        let alpha = 0.7;
        let beta = -0.4;
        let out = affine_anchor_moment_vector(alpha, beta, f64::NEG_INFINITY, f64::INFINITY, 4);
        let s = (1.0 + beta * beta).sqrt();
        let mu = -alpha * beta / (1.0 + beta * beta);
        // RAW (unnormalized) whole-line moments of the affine anchor
        // `exp(-½(alpha + beta·z)²)·exp(-½z²)`, an unnormalized Gaussian with
        // mean `mu` and variance `1/s²`. Its raw moments carry the `√(2π)` mass
        // factor: M0 = √(2π)·scale, M1 = √(2π)·scale·mu,
        // M2 = √(2π)·scale·(mu² + 1/s²), where the anchor amplitude
        // `scale = exp(-alpha² / 2s²) / s`.
        let scale = (-alpha * alpha / (2.0 * s * s)).exp() / s;
        let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
        assert!((out[0] - scale * sqrt_2pi).abs() < 1e-12);
        assert!((out[1] - scale * sqrt_2pi * mu).abs() < 1e-12);
        assert!((out[2] - scale * sqrt_2pi * (mu * mu + 1.0 / (s * s))).abs() < 1e-10);
    }

    #[test]
    fn affine_anchor_handles_large_finite_slope_and_intercept() {
        let scale = 1.0e200;
        let mass = std::f64::consts::TAU.sqrt() * (-0.5_f64).exp() / scale;
        for beta in [scale, -scale] {
            let mu = -beta.signum();
            for (left, right) in [(f64::NEG_INFINITY, f64::INFINITY), (mu - 1.0, mu + 1.0)] {
                let moments = affine_anchor_moment_vector(scale, beta, left, right, 4);
                for (degree, moment) in moments.iter().enumerate() {
                    let expected = mass * mu.powi(degree as i32);
                    assert!((moment / expected - 1.0).abs() < 4.0e-15,
                        "degree {degree}: {moment} vs {expected}");
                }
            }
            let value = affine_value_from_moment_primitive(scale, beta,
                f64::NEG_INFINITY, f64::INFINITY).unwrap().value;
            assert!((value - normal_cdf(1.0)).abs() < 2.0 * f64::EPSILON);
        }
    }

    #[test]
    fn affine_anchor_retains_high_moments_after_anchor_underflow() {
        let alpha = 40.0 * std::f64::consts::SQRT_2;
        let moments = affine_anchor_moment_vector(alpha, 1.0,
            f64::NEG_INFINITY, f64::INFINITY, 64);
        assert_eq!(moments[0], 0.0);

        // Independent whole-line Gaussian recurrence in log space:
        // |E Z^n| = |mu| |E Z^(n-1)| + (n-1) variance |E Z^(n-2)|.
        // All summands have the same sign for a fixed n, so no binomial
        // expansion or affine-anchor implementation is reused by the oracle.
        let mean_magnitude = alpha / 2.0;
        let log_mean = mean_magnitude.ln();
        let log_variance = 0.5_f64.ln();
        let mut log_moments = [0.0_f64; 65];
        log_moments[1] = log_mean;
        for degree in 2..=64 {
            let a = log_mean + log_moments[degree - 1];
            let b = ((degree - 1) as f64).ln() + log_variance + log_moments[degree - 2];
            let largest = a.max(b);
            log_moments[degree] = largest + ((a.min(b) - largest).exp()).ln_1p();
        }
        let log_mass = -alpha * alpha / 4.0 + 0.5 * std::f64::consts::PI.ln();
        for degree in [24, 63, 64] {
            let expected = (log_mass + log_moments[degree]).exp()
                * if degree % 2 == 0 { 1.0 } else { -1.0 };
            assert!(expected != 0.0 && moments[degree].is_finite());
            assert!((moments[degree] / expected - 1.0).abs() < 3.0e-11,
                "degree {degree}: {} vs {expected}", moments[degree]);
        }
    }

    #[test]
    fn denested_cell_first_derivatives_match_exact_integrands() {
        let score_span = LocalSpanCubic {
            left: -0.75,
            right: 0.25,
            c0: 0.08,
            c1: -0.03,
            c2: 0.02,
            c3: -0.01,
        };
        let link_span = LocalSpanCubic {
            left: -0.6,
            right: 0.9,
            c0: -0.05,
            c1: 0.04,
            c2: -0.02,
            c3: 0.015,
        };
        let a = 0.3;
        let b = -0.7;
        let coeffs = denested_cell_coefficients(score_span, link_span, a, b);
        let cell = DenestedCubicCell {
            left: score_span.left,
            right: score_span.right,
            c0: coeffs[0],
            c1: coeffs[1],
            c2: coeffs[2],
            c3: coeffs[3],
        };
        for z in [-0.75, -0.3, 0.1, 0.25] {
            let u = a + b * z;
            let index = u + b * score_span.evaluate(z) + link_span.evaluate(u);
            assert!((cell.eta(z) - index).abs() < 1e-13);
        }
        let state = evaluate_cell_moments(cell, 24).expect("cell moments");
        let (dc_da, dc_db) = denested_cell_coefficient_partials(score_span, link_span, a, b);
        let exact_a = cell_first_derivative_from_moments(&dc_da, &state.moments).expect("a");
        let exact_b = cell_first_derivative_from_moments(&dc_db, &state.moments).expect("b");

        let eta_a = |z: f64| 1.0 + link_span.first_derivative(a + b * z);
        let eta_b = |z: f64| z + score_span.evaluate(z) + z * link_span.first_derivative(a + b * z);
        let numeric_a = simpson_integral(cell.left, cell.right, 5000, |z| {
            eta_a(z) * (-cell.q(z)).exp() * INV_TWO_PI
        });
        let numeric_b = simpson_integral(cell.left, cell.right, 5000, |z| {
            eta_b(z) * (-cell.q(z)).exp() * INV_TWO_PI
        });
        assert!((exact_a - numeric_a).abs() < 1e-8);
        assert!((exact_b - numeric_b).abs() < 1e-8);
    }

    #[test]
    fn evaluate_cell_moments_matches_numeric_integrals() {
        let cell = DenestedCubicCell {
            left: -0.9,
            right: 0.8,
            c0: 0.15,
            c1: -0.35,
            c2: 0.11,
            c3: -0.07,
        };
        let state = evaluate_cell_moments(cell, 6).expect("cell moments");
        let value_numeric = simpson_integral(cell.left, cell.right, 4000, |z| {
            normal_cdf(cell.eta(z)) * normal_pdf(z)
        });
        assert!((state.value - value_numeric).abs() < 1e-9);
        for degree in 0..=6 {
            let target = simpson_integral(cell.left, cell.right, 4000, |z| {
                z.powi(degree as i32) * (-cell.q(z)).exp()
            });
            assert!((state.moments[degree] - target).abs() < 1e-9);
        }
    }

    /// A finite cell with the cubic `e0 + e1·δ + e2·δ² + e3·δ³`, `δ = z − center`.
    fn cell_about(center: f64, half_width: f64, [e0, e1, e2, e3]: [f64; 4]) -> DenestedCubicCell {
        DenestedCubicCell {
            left: center - half_width,
            right: center + half_width,
            c0: ((-e3 * center + e2) * center - e1) * center + e0,
            c1: (3.0 * e3 * center - 2.0 * e2) * center + e1,
            c2: e2 - 3.0 * e3 * center,
            c3: e3,
        }
    }

    fn order_of(cell: DenestedCubicCell, max_degree: usize) -> usize {
        finite_cell_order([cell.left, cell.right], &[cell.c0, cell.c1, cell.c2, cell.c3], max_degree)
    }

    /// The largest error of the rule with `order` nodes on `cell`, over what [`finite_cell_order`]
    /// promises plus the rounding of both sums: one unit roundoff of the value, and of `σᵏ·M_0` for
    /// every moment. The reference takes eight panels of the cell, each with the largest rule.
    fn error_over_promise(cell: DenestedCubicCell, max_degree: usize, order: usize) -> f64 {
        const PANELS: usize = 8;
        let largest = gl_rule(TERMINAL_GL_ORDER);
        let edge = |k: usize| match k {
            PANELS => cell.right,
            _ => cell.left + (cell.right - cell.left) * k as f64 / PANELS as f64,
        };
        let mut moments = vec![0.0; max_degree + 1];
        let mut value = 0.0;
        let mut rounding = vec![0.0; max_degree + 1];
        let mut value_rounding = 0.0;
        for panel in 0..PANELS {
            let part = DenestedCubicCell { left: edge(panel), right: edge(panel + 1), ..cell };
            value += finite_cell_value_by_rule(part, largest);
            for (sum, moment) in
                moments.iter_mut().zip(finite_cell_moments_by_rule(part, max_degree, largest))
            {
                *sum += moment;
            }
            // Each term's own rounding: its sums and products, and the exponent, which magnifies the
            // rounding of the node and of the cubic.
            let half_width = 0.5 * (part.right - part.left);
            for (node, weight) in largest.nodes.iter().zip(&largest.weights) {
                let z = 0.5 * (part.left + part.right) + half_width * node;
                let eta = cell.eta(z);
                let cubic = polynomial_value(&[cell.c0, cell.c1, cell.c2, cell.c3].map(f64::abs), z.abs());
                let sums = accumulation_growth(TERMINAL_GL_ORDER + NON_AFFINE_VALUE_TERM_OPERATIONS + max_degree);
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
        let farthest = cell.left.abs().max(cell.right.abs());
        let nearest = 0.0_f64.clamp(cell.left, cell.right).abs();
        let scale = farthest.min(nearest.max(1.0));
        let rule = gl_rule(order);
        let by_rule = finite_cell_moments_by_rule(cell, max_degree, rule);
        // Below the normal numbers a relative promise says nothing.
        let over = |error: f64, promised: f64| error.abs() / (promised + f64::MIN_POSITIVE);
        let value_error = finite_cell_value_by_rule(cell, rule) - value;
        let mut errors = vec![over(value_error, UNIT_ROUNDOFF * value + 2.0 * value_rounding)];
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
                let rule = gl_rule(order);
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
                assert!(
                    (got - want).abs() <= 1e-11 * size + f64::MIN_POSITIVE,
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
            let order = order_of(cell, max_degree);
            orders.push(order);
            if order == TERMINAL_GL_ORDER {
                continue;
            }
            let ratio = error_over_promise(cell, max_degree, order);
            if !(ratio <= worst.0) {
                worst = (ratio, format!("{cell:?}, degree {max_degree}, {order} nodes"));
            }
            let half = (order / 2).next_multiple_of(GL_LANES);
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
                let orders = [9, 16].map(|degree| order_of(cell, degree));
                assert!(orders[0] <= 20 && orders[1] <= 28, "{orders:?} nodes for {cell:?}");
            }
        }
    }

    #[test]
    fn wide_nonaffine_cell_preserves_moments_under_partition_932() {
        // Small nonzero survival slopes send link-knot crossings far into the
        // Gaussian tails. Splitting such a cell changes neither its polynomial
        // nor its integral. Two quadrature rules that both miss the mass must
        // not certify a zero moment vector.
        let cell = DenestedCubicCell {
            left: 3.0,
            right: 10_000.0,
            c0: 0.2,
            c1: 0.0003,
            c2: 0.000001,
            c3: 0.000000001,
        };
        let whole = evaluate_cell_moments(cell, 32).expect("wide cell");
        let breaks = [3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 10_000.0];
        let mut partitioned = vec![0.0; 33];
        let mut partitioned_value = 0.0;
        for interval in breaks.windows(2) {
            let part = evaluate_cell_moments(
                DenestedCubicCell {
                    left: interval[0],
                    right: interval[1],
                    ..cell
                },
                32,
            )
            .expect("partition cell");
            partitioned_value += part.value;
            for (sum, contribution) in partitioned.iter_mut().zip(&part.moments) {
                *sum += contribution;
            }
        }
        assert!(
            partitioned[0] > 0.001,
            "the Gaussian tail carries real mass"
        );
        assert!(
            whole.value.is_finite()
                && (whole.value - partitioned_value).abs() <= 1e-10 * partitioned_value.abs(),
            "cell value: whole={:.17e}, partitioned={partitioned_value:.17e}",
            whole.value
        );
        for (degree, (&whole, &split)) in whole.moments.iter().zip(&partitioned).enumerate() {
            assert!(
                whole.is_finite() && (whole - split).abs() <= 1e-10 * split.abs(),
                "moment {degree}: whole={whole:.17e}, partitioned={split:.17e}"
            );
        }
    }

    #[test]
    fn partition_builder_without_breaks_returns_single_global_cell() {
        let cells = build_denested_partition_cells_with_tails(
            0.3,
            -0.4,
            &[],
            &[],
            |z| {
                if z.is_nan() {
                    return Err("probe z is NaN".to_string());
                }
                Ok(LocalSpanCubic {
                    left: 0.0,
                    right: 1.0,
                    c0: 0.0,
                    c1: 0.0,
                    c2: 0.0,
                    c3: 0.0,
                })
            },
            |u| {
                if u.is_nan() {
                    return Err("probe u is NaN".to_string());
                }
                Ok(LocalSpanCubic {
                    left: 0.0,
                    right: 1.0,
                    c0: 0.0,
                    c1: 0.0,
                    c2: 0.0,
                    c3: 0.0,
                })
            },
        )
        .expect("global cell");
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].cell.left, f64::NEG_INFINITY);
        assert_eq!(cells[0].cell.right, f64::INFINITY);
        assert!(cells[0].cell.c2.abs() < 1e-12);
        assert!(cells[0].cell.c3.abs() < 1e-12);
    }

    #[test]
    fn batched_cell_moment_max_degree_matches_direct_non_affine_grid() {
        let cells = [
            DenestedCubicCell {
                left: -2.0,
                right: -0.25,
                c0: -0.7,
                c1: 0.8,
                c2: 0.015,
                c3: -0.004,
            },
            DenestedCubicCell {
                left: -0.5,
                right: 0.75,
                c0: 0.2,
                c1: -0.35,
                c2: -0.025,
                c3: 0.0,
            },
            DenestedCubicCell {
                left: 0.1,
                right: 1.6,
                c0: 0.4,
                c1: 0.25,
                c2: 0.01,
                c3: 0.006,
            },
            DenestedCubicCell {
                left: -1.25,
                right: 2.25,
                c0: -0.1,
                c1: 0.55,
                c2: -0.012,
                c3: 0.003,
            },
        ];
        for cell in cells {
            let branch = branch_cell(cell).expect("branch");
            if branch == ExactCellBranch::Affine {
                continue;
            }
            let batched =
                evaluate_non_affine_cell_state(cell, branch, 21).expect("degree-21 state");
            for degree in [9usize, 15, 21] {
                let direct =
                    evaluate_non_affine_cell_state(cell, branch, degree).expect("direct state");
                assert_eq!(batched.branch, direct.branch);
                let denom = direct.value.abs().max(1.0);
                assert!(((batched.value - direct.value).abs() / denom) < 1e-10);
                for k in 0..=degree {
                    let denom = direct.moments[k].abs().max(1.0);
                    let rel = (batched.moments[k] - direct.moments[k]).abs() / denom;
                    assert!(
                        rel < 1e-10,
                        "cell={cell:?} degree={degree} moment={k} rel={rel:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn derivative_moment_evaluator_matches_value_evaluator_moments() {
        let cells = [
            DenestedCubicCell {
                left: -2.0,
                right: -0.4,
                c0: 0.15,
                c1: -0.8,
                c2: 0.0,
                c3: 0.0,
            },
            DenestedCubicCell {
                left: -0.75,
                right: 1.4,
                c0: -0.25,
                c1: 0.6,
                c2: 0.12,
                c3: 0.0,
            },
            DenestedCubicCell {
                left: -1.1,
                right: 0.9,
                c0: 0.35,
                c1: -0.3,
                c2: 0.05,
                c3: -0.015,
            },
        ];
        for cell in cells {
            for degree in [4usize, 9, 15, 21] {
                let full = evaluate_cell_moments(cell, degree).expect("full moments");
                let derivative = evaluate_cell_derivative_moments_uncached(cell, degree)
                    .expect("derivative moments");
                assert_eq!(full.branch, derivative.branch);
                assert_eq!(full.moments.len(), derivative.moments.len());
                for k in 0..full.moments.len() {
                    assert_eq!(full.moments[k].to_bits(), derivative.moments[k].to_bits());
                }
            }
        }
    }

    /// Locks in numerical equivalence of the optimized
    /// `evaluate_non_affine_cell_state` against an inline reference
    /// implementation that mirrors the prior pre-fold structure
    /// (separate `cell.eta(z)` / `cell.q(z)` calls; post-loop
    /// `* half_width`; trailing `value_integral * half_width / sqrt(TAU)`).
    /// Any drift larger than 1e-13 relative would indicate the hot-path
    /// rewrite changed the math.
    #[test]
    fn non_affine_cell_state_matches_prefold_reference_to_1e_minus_13() {
        // Reference: byte-for-byte the structure of the previous
        // implementation. Kept local to this test to avoid leaking a second
        // public surface.
        fn reference(
            cell: DenestedCubicCell,
            branch: ExactCellBranch,
            max_degree: usize,
        ) -> CellMomentState {
            let mut moments: CellMomentVec = smallvec![0.0_f64; max_degree + 1];
            let mut value_integral = 0.0_f64;
            let center = 0.5 * (cell.left + cell.right);
            let half_width = 0.5 * (cell.right - cell.left);
            let terminal = gl_rule(TERMINAL_GL_ORDER);
            for (&node, &weight) in terminal.nodes.iter().zip(terminal.weights.iter()) {
                let z = center + half_width * node;
                let eta = cell.eta(z);
                let moment_weight = weight * (-cell.q(z)).exp();
                let mut z_pow = 1.0_f64;
                for moment in &mut moments {
                    *moment = moment_weight.mul_add(z_pow, *moment);
                    z_pow *= z;
                }
                value_integral += weight * (-0.5 * z * z).exp() * normal_cdf(eta);
            }
            for moment in &mut moments {
                *moment *= half_width;
            }
            let value = value_integral * half_width / (std::f64::consts::TAU).sqrt();
            CellMomentState {
                branch,
                value,
                value_rounding: accumulation_growth(
                    TERMINAL_GL_ORDER + NON_AFFINE_VALUE_TERM_OPERATIONS,
                ) * value,
                moments,
            }
        }

        // Hand-rolled inputs that cross both Quartic and Sextic branches and
        // exercise positive/negative coefficients, asymmetric intervals, and
        // a wide degree range (matches survival_marginal_slope's degree=9
        // production call as well as the bernoulli outer-step degree=24).
        let cells = [
            DenestedCubicCell {
                left: -1.25,
                right: -0.2,
                c0: -0.35,
                c1: 0.85,
                c2: 0.04,
                c3: -0.015,
            },
            DenestedCubicCell {
                left: -0.2,
                right: 0.55,
                c0: 0.12,
                c1: -0.65,
                c2: -0.025,
                c3: 0.02,
            },
            DenestedCubicCell {
                left: 0.55,
                right: 1.6,
                c0: 0.42,
                c1: 0.35,
                c2: 0.018,
                c3: 0.012,
            },
            DenestedCubicCell {
                left: -3.0,
                right: -1.0,
                c0: 1.7,
                c1: -0.4,
                c2: 0.11,
                c3: -0.07,
            },
        ];
        let degrees = [0_usize, 4, 9, 16, 24];
        for cell in cells {
            let branch = branch_cell(cell).expect("branch");
            assert_ne!(branch, ExactCellBranch::Affine);
            for max_degree in degrees {
                let actual = evaluate_non_affine_cell_state(cell, branch, max_degree)
                    .expect("optimized non-affine");
                let expected = reference(cell, branch, max_degree);
                assert_eq!(actual.branch, expected.branch);
                assert_eq!(actual.moments.len(), expected.moments.len());
                let denom_v = expected.value.abs().max(1.0);
                let rel_v = (actual.value - expected.value).abs() / denom_v;
                let actual_v = actual.value;
                let expected_v = expected.value;
                assert!(
                    rel_v <= 1e-13,
                    "value rel mismatch for {cell:?} degree {max_degree}: \
                     actual={actual_v:.17e} expected={expected_v:.17e} rel={rel_v:.3e}"
                );
                for (k, (lhs, rhs)) in actual
                    .moments
                    .iter()
                    .zip(expected.moments.iter())
                    .enumerate()
                {
                    let denom = rhs.abs().max(1.0);
                    let rel = (lhs - rhs).abs() / denom;
                    assert!(
                        rel <= 1e-13,
                        "moment {k} rel mismatch for {cell:?} degree {max_degree}: \
                         actual={lhs:.17e} expected={rhs:.17e} rel={rel:.3e}"
                    );
                }

                // Also lock in the derivative-state path on the same
                // inputs so the (parallel) edit there can't drift.
                let actual_deriv =
                    evaluate_non_affine_cell_derivative_state(cell, branch, max_degree)
                        .expect("optimized derivative");
                for (k, (lhs, rhs)) in actual_deriv
                    .moments
                    .iter()
                    .zip(expected.moments.iter())
                    .enumerate()
                {
                    let denom = rhs.abs().max(1.0);
                    let rel = (lhs - rhs).abs() / denom;
                    assert!(
                        rel <= 1e-13,
                        "deriv moment {k} rel mismatch for {cell:?} degree {max_degree}: \
                         actual={lhs:.17e} expected={rhs:.17e} rel={rel:.3e}"
                    );
                }
            }
        }
    }

    // gam#1454 resolution. The reported defect ("survival flex directional
    // third[g,w0] wrong: candidate f_au_dir/f_aa_dir missing self-flux") posited
    // a MISSING third-order Leibniz self-flux at the moving link-knot crossings.
    // This regression establishes the two facts that, together, prove the
    // implicit-intercept third-order tower
    // (`row_primary_third_contracted_recompute*`) is CORRECT to add no such flux:
    //
    //   (1) The third-derivative integrand `F_rst` genuinely DOES jump across a
    //       C²-link knot — its third coefficient slice carries `c_rst ∝ 6·α₃`,
    //       and `α₃` (the spline's third `z`-derivative) is the one piece a C²
    //       cubic spline leaves discontinuous. So the jump is real and the
    //       third-derivative boundary integrand's flux formula is exact
    //       (verified by FD of a direct ∂/∂edge of the third-integral sum —
    //       a FOURTH-order scenario that pins the integrand, not the tower).
    //
    //   (2) Every boundary term in the Leibniz expansion of a THIRD derivative,
    //       however, evaluates an integrand of order ≤ 2 at the moving edge
    //       (one of the three differentiations is spent moving the boundary).
    //       The second-derivative integrand `F_rs` is CONTINUOUS across the same
    //       C² knot (its slices reach at most `α₂ + 3α₃·shift`, i.e. ½·η''(u*),
    //       which a C² spline keeps continuous). Hence the shared-edge flux
    //       `velocity·(F_rs^L − F_rs^R)` telescopes to ZERO, and the tower's
    //       third-order self-flux is a genuine no-op. The real residual lives in
    //       the interior implicit-intercept assembly, not at the boundary.

}
