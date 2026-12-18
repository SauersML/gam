//! The kernels of a smooth on the sphere, and their derivatives in latitude and longitude.
//!
//! `K(γ) = (1/4π) Σ_{ℓ≥1} (2ℓ+1)·[ℓ(ℓ+1)]^{−m}·P_ℓ(cos γ)`, with the angle `γ` between two places,
//! reproduces the functions on the sphere whose squared norm is `‖Δ^{m/2} f‖²`.

use super::polylog::{dilog_of_complement, dilog_unit, trilog_unit};
use super::*;

/// The kernel between the rows of `data` and the `centers`, or its partial derivatives of one
/// `order` in the latitude and the longitude of the row, per unit of the input:
/// `(rows, centers, 2^order)`.
///
/// They go through `u = sin²(γ/2)`: `∂K = K'(u)·∂u` and `∂²K = K''(u)·∂u ∂uᵀ + K'(u)·∂²u`. The
/// same product through `cos γ` is `∞ · 0` in a cusp and has no digits left close to one (#2489),
/// and the centers are rows of the data.
pub(crate) fn sphere_kernel_partials(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
    order: usize,
) -> Result<Array3<f64>, BasisError> {
    let kernel = Kernel::new(spec)?;
    let degree = radians_per_unit(spec.radians);
    let unit = degree.powi(order as i32);
    let place = |point: ArrayView1<'_, f64>| Place::new(point[0] * degree, point[1] * degree);
    let centers: Vec<Place> = centers.outer_iter().map(place).collect();
    let mut out = Array3::<f64>::zeros((data.nrows(), centers.len(), 1 << order));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(data.axis_iter(Axis(0)))
        .try_for_each(|(mut row, point)| -> Result<(), BasisError> {
            let point = place(point);
            for (mut partials, &center) in row.outer_iter_mut().zip(&centers) {
                let angle = HalfAngle::between(point, center);
                if order == 0 {
                    partials[0] = kernel.derivative::<0>(angle);
                    continue;
                }
                let ([lat, lon], [lat_lat, lat_lon, lon_lon]) =
                    HalfAngle::partials(point, center);
                let at_center = angle.u == 0.0;
                if order == 1 {
                    // At its center a kernel has a peak, where the slope is zero, or a cusp,
                    // where zero is the one value that prefers no direction.
                    if !at_center {
                        let slope = kernel.derivative::<1>(angle);
                        partials[0] = slope * lat * unit;
                        partials[1] = slope * lon * unit;
                    }
                    continue;
                }
                if at_center && matches!(kernel, Kernel::Closed(2)) {
                    crate::bail_invalid_basis!(
                        "a smooth on the sphere with penalty_order=2 has no second derivative at \
                         its centers, and one of the points is a center; take penalty_order=3 or \
                         points beside the centers"
                    );
                }
                let slope = kernel.derivative::<1>(angle);
                // `K''` can be infinite at the center, where `∂u` is zero.
                let bend = if at_center { 0.0 } else { kernel.derivative::<2>(angle) };
                let mixed = bend * lat * lon + slope * lat_lon;
                partials[0] = (bend * lat * lat + slope * lat_lat) * unit;
                partials[1] = mixed * unit;
                partials[2] = mixed * unit;
                partials[3] = (bend * lon * lon + slope * lon_lon) * unit;
            }
            Ok(())
        })?;
    if !out.iter().all(|value| value.is_finite()) {
        crate::bail_invalid_basis!("the kernel on the sphere or its derivative is not finite");
    }
    Ok(out)
}

/// A place on the sphere.
#[derive(Clone, Copy)]
struct Place {
    sin_lat: f64,
    cos_lat: f64,
    sin_lon: f64,
    cos_lon: f64,
}

impl Place {
    fn new(lat: f64, lon: f64) -> Self {
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        Self { sin_lat, cos_lat, sin_lon, cos_lon }
    }
}

/// The angle `γ` between two places as `u = sin²(γ/2)` and `v = cos²(γ/2)`.
///
/// The scalar product of two unit vectors gives `cos γ`, and close to 1 that has few digits of `γ`:
/// for places `10⁻⁶` degrees apart, 10 cm on the earth, `u` would be off by 27 %, and `K(0)` would
/// depend on the center (#2489). Here `u` and `v` are sums of squares, so nothing cancels. The one
/// that is small has all its digits, and `u` is exactly 0 between a place and itself.
#[derive(Clone, Copy)]
struct HalfAngle {
    u: f64,
    v: f64,
}

impl HalfAngle {
    /// `u = sin²(Δφ/2) + cos φ cos φ' sin²(Δψ/2)`. The opposite of the second place, at `−φ'` and
    /// `ψ' + π`, has the angle `π − γ`, so the same formula gives `v`.
    #[inline]
    fn between(a: Place, b: Place) -> Self {
        // `4 sin²(Δ/2)` is the squared distance of the angles' points on the unit circle.
        let square = |x: f64, y: f64| x * x + y * y;
        let across = a.cos_lat - b.cos_lat;
        let both = a.cos_lat * b.cos_lat;
        let u = square(a.sin_lat - b.sin_lat, across)
            + both * square(a.sin_lon - b.sin_lon, a.cos_lon - b.cos_lon);
        let v = square(a.sin_lat + b.sin_lat, across)
            + both * square(a.sin_lon + b.sin_lon, a.cos_lon + b.cos_lon);
        Self { u: (0.25 * u).clamp(0.0, 1.0), v: (0.25 * v).clamp(0.0, 1.0) }
    }

    /// The first partial derivatives of `u` in the latitude and the longitude of `a`, and the
    /// second ones: twice in the latitude, in both, twice in the longitude.
    #[inline]
    fn partials(a: Place, b: Place) -> ([f64; 2], [f64; 3]) {
        let sin_dlat = a.sin_lat * b.cos_lat - a.cos_lat * b.sin_lat;
        let cos_dlat = a.cos_lat * b.cos_lat + a.sin_lat * b.sin_lat;
        let sin_dlon = a.sin_lon * b.cos_lon - a.cos_lon * b.sin_lon;
        let cos_dlon = a.cos_lon * b.cos_lon + a.sin_lon * b.sin_lon;
        let (sin_gap, cos_gap) = (a.sin_lon - b.sin_lon, a.cos_lon - b.cos_lon);
        let u_lon = 0.25 * (sin_gap * sin_gap + cos_gap * cos_gap);
        (
            [
                0.5 * sin_dlat - a.sin_lat * b.cos_lat * u_lon,
                0.5 * a.cos_lat * b.cos_lat * sin_dlon,
            ],
            [
                0.5 * cos_dlat - a.cos_lat * b.cos_lat * u_lon,
                -0.5 * a.sin_lat * b.cos_lat * sin_dlon,
                0.5 * a.cos_lat * b.cos_lat * cos_dlon,
            ],
        )
    }
}

/// The kernel of one smooth.
enum Kernel {
    /// The complete sum for the penalty order 2 or 3.
    Closed(usize),
    /// `Σ c_ℓ P_ℓ(cos γ)` with these `c_ℓ`.
    Series(Vec<f64>),
}

/// The complete sum has no closed form at `m = 4`. After so many degrees the rest is `2·10⁻¹²` of
/// the kernel at its center.
const FOURTH_ORDER_DEGREES: usize = 96;

impl Kernel {
    fn new(spec: &SphericalSplineBasisSpec) -> Result<Self, BasisError> {
        let m = spec.penalty_order;
        let degrees = match spec.wahba_kernel {
            SphereWahbaKernel::SobolevTruncated { lmax } => usize::from(lmax),
            // The terms fall like `ℓ^{1−2m}`, so this sum has no value at the center (#2475).
            SphereWahbaKernel::Sobolev if m == 1 => crate::bail_invalid_basis!(
                "a smooth on the sphere with penalty_order=1 needs lmax=, such as lmax=50: \
                 without a last degree its kernel is infinite where two points meet; or take \
                 penalty_order=2 or 3"
            ),
            SphereWahbaKernel::Sobolev if m <= 3 => return Ok(Self::Closed(m)),
            SphereWahbaKernel::Sobolev => FOURTH_ORDER_DEGREES,
        };
        // The constant has no roughness and no part in the kernel.
        let coefficients = (1..=degrees).map(|degree| {
            let l = degree as f64;
            let roughness = (l * (l + 1.0)).powi(m as i32);
            (2.0 * l + 1.0) / (4.0 * std::f64::consts::PI * roughness)
        });
        Ok(Self::Series(std::iter::once(0.0).chain(coefficients).collect()))
    }

    /// `dᵒK/duᵒ` for the `ORDER` 0, 1 or 2. At the center, `u = 0`, the closed forms have no
    /// second one, and `m = 2` no first.
    #[inline]
    fn derivative<const ORDER: usize>(&self, angle: HalfAngle) -> f64 {
        match self {
            Self::Closed(m) => {
                closed_form::<ORDER>(angle, *m) / (4.0 * std::f64::consts::PI)
            }
            Self::Series(coefficients) => {
                // `cos γ = 1 − 2u`
                let cos_gamma = (angle.v - angle.u).clamp(-1.0, 1.0);
                (-2.0_f64).powi(ORDER as i32) * legendre_series::<ORDER>(cos_gamma, coefficients)
            }
        }
    }
}

/// `4π dᵒK/duᵒ` for `m = 2` and `3`. The values are in Beatson and zu Castell, Thinplate Splines on
/// the Sphere, SIGMA 14 (2018) 083, section 6.2, and `Li₂'(z) = −ln(1−z)/z`, `Li₃'(z) = Li₂(z)/z`
/// give the rest.
#[inline]
fn closed_form<const ORDER: usize>(HalfAngle { u, v }: HalfAngle, m: usize) -> f64 {
    if ORDER == 0 {
        let sixth = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        // At a center `v` is 1 only up to its rounding, and this takes `Li₂(v)` from `u = 0`.
        let dilog_v = dilog_of_complement(u, v);
        if m == 2 {
            return dilog_v + 1.0 - sixth;
        }
        let product = if u == 0.0 { 0.0 } else { u.ln() * dilog_unit(u) };
        return -2.0 * trilog_unit(u) - dilog_v + product + 2.0 * trilog_unit(1.0) + sixth - 2.0;
    }
    // A number close to 1 has few digits of its logarithm. The other half has them all.
    let ln_u = if v <= 0.5 { (-v).ln_1p() } else { u.ln() };
    let ln_v = if u <= 0.5 { (-u).ln_1p() } else { v.ln() };
    // Opposite the center, at `v = 0`, these three are at their limits.
    let ratio = if v == 0.0 { -1.0 } else { ln_u / v };
    let product = if v == 0.0 { 0.0 } else { ln_u * ln_v };
    let second = if v == 0.0 { 0.5 } else { (v / u + ln_u) / (v * v) };
    match (ORDER, m) {
        (1, 2) => ratio,
        // `ln u` cancels.
        (1, _) if u == 0.0 => -1.0,
        (1, _) => -dilog_unit(u) / u - ratio - product / u,
        (_, 2) => second,
        _ => (dilog_unit(u) + u * ratio + product) / (u * u) - second,
    }
}

/// `Σ_ℓ c_ℓ P_ℓ` at `cos_gamma`, differentiated `ORDER` times with respect to it.
///
/// ```text
///   P_ℓ(x) = ((2ℓ − 1)·x·P_{ℓ−1}(x) − (ℓ − 1)·P_{ℓ−2}(x)) / ℓ
///   P'_ℓ(x) = (2ℓ − 1)·P_{ℓ−1}(x) + P'_{ℓ−2}(x),   and the same once more for P''_ℓ
/// ```
///
/// These recurrences hold on the closed interval. The usual
/// `P'_ℓ = ℓ(P_{ℓ−1} − x·P_ℓ)/(1 − x²)` is `0/0` at the ends and loses half the digits near them.
#[inline]
fn legendre_series<const ORDER: usize>(x: f64, coefficients: &[f64]) -> f64 {
    // [P, P', P''] at degrees ℓ − 2 and ℓ − 1.
    let mut before = [1.0, 0.0, 0.0];
    let mut last = [x, 1.0, 0.0];
    let first = coefficients.iter().zip([before[ORDER], last[ORDER]]);
    let mut sum: f64 = first.map(|(coefficient, p)| coefficient * p).sum();
    for (degree, coefficient) in coefficients.iter().enumerate().skip(2) {
        let l = degree as f64;
        let odd = 2.0 * l - 1.0;
        let mut next = [(odd * x * last[0] - (l - 1.0) * before[0]) / l, 0.0, 0.0];
        for k in 1..=ORDER {
            next[k] = odd * last[k - 1] + before[k];
        }
        sum += coefficient * next[ORDER];
        before = last;
        last = next;
    }
    sum
}

#[cfg(test)]
mod tests;
