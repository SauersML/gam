//! Responses on a manifold: what a `response_geometry` label names ([`ResponseGeometry`]),
//! the base point its tangent chart sits at, the maps between the two, and an orthonormal
//! basis of the tangent space there ([`TangentFrame`]).
//!
//! The sphere and the simplex have their own maps and means in their own modules. The other
//! geometries ([`ResponseManifold`]) share one Riemannian Fréchet mean, a safeguarded
//! Karcher iteration, and take their maps from [`RiemannianManifold`].

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use opt::{BacktrackConfig, backtracking_line_search, constants};
use std::{cell::Cell, convert::Infallible, fmt};

use crate::manifold::RiemannianManifold;
use crate::manifolds::constant_curvature::ConstantCurvature;
use crate::{
    GeometryError, GeometryResult, GrassmannManifold, SpdManifold, SphereManifold, StiefelManifold,
};

/// A fittable curved response geometry. Each variant carries the shape the user
/// requested; the embedding/ambient flat dimension is fixed by that shape and
/// is the column count of the `values` matrix the caller supplies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResponseManifold {
    /// Symmetric positive-definite `n×n` matrices, flattened row-major to `n²`
    /// ambient coordinates (the layout [`SpdManifold`] uses).
    Spd { n: usize },
    /// `k`-dimensional subspaces of `ℝⁿ`, represented by an orthonormal `n×k`
    /// frame flattened to `n·k` ambient coordinates.
    Grassmann { k: usize, n: usize },
    /// Orthonormal `k`-frames in `ℝⁿ`, flattened to `n·k` ambient coordinates.
    Stiefel { k: usize, n: usize },
    /// The Poincaré ball of dimension `d` with curvature `κ < 0`.
    Poincare { dim: usize, curvature: f64 },
    /// Constant-curvature manifold `M_κ` of dimension `d` with curvature `κ`
    /// (any finite real value). `κ > 0` → spherical, `κ = 0` → flat (Euclidean
    /// up to scale), `κ < 0` → hyperbolic (Poincaré ball). Unlike `Poincare`,
    /// which fixes `κ < 0`, this variant accepts any curvature including zero
    /// and positive values, and is the target for curvature-as-estimand fits
    /// where `κ̂` is optimized over all of ℝ (#1104).
    ConstantCurvature { dim: usize, kappa: f64 },
}

impl ResponseManifold {
    /// Ambient (flattened) coordinate count: the column width of the `values`
    /// matrix and the `base` vector.
    pub fn ambient_dim(&self) -> usize {
        match self {
            Self::Spd { n } => n * n,
            Self::Grassmann { k, n } | Self::Stiefel { k, n } => n * k,
            Self::Poincare { dim, .. } | Self::ConstantCurvature { dim, .. } => *dim,
        }
    }

    /// Radius of a geodesic support ball that certifies a stationary Karcher
    /// point as the unique global Fréchet mean. `None` denotes a Hadamard
    /// geometry, where squared distance is globally geodesically convex and no
    /// finite support-radius gate is needed.
    ///
    /// The positive-curvature radii are the conservative strong-convexity bound
    /// `½ min(inj_lower, π/(2√K_max))`, specialized to each canonical metric:
    /// `K_max=1` for projective/spherical `k=1`, `K_max=2` for Grassmann,
    /// `K_max=5/4` for canonical Stiefel, and `K_max=κ` for a spherical
    /// constant-curvature response. These are geometric invariants, not solver
    /// tuning knobs.
    fn frechet_uniqueness_radius(&self) -> Option<f64> {
        match self {
            Self::Spd { .. } | Self::Poincare { .. } => None,
            Self::Grassmann { k: 1, .. } | Self::Stiefel { k: 1, .. } => {
                Some(std::f64::consts::FRAC_PI_4)
            }
            Self::Grassmann { .. } => Some(std::f64::consts::PI / (4.0 * 2.0_f64.sqrt())),
            Self::Stiefel { .. } => Some(std::f64::consts::PI / (2.0 * 5.0_f64.sqrt())),
            Self::ConstantCurvature { kappa, .. } if *kappa > 0.0 => {
                Some(std::f64::consts::PI / (4.0 * kappa.sqrt()))
            }
            Self::ConstantCurvature { .. } => None,
        }
    }

    fn riemannian(&self) -> GeometryResult<Box<dyn RiemannianManifold>> {
        Ok(match *self {
            Self::Spd { n } => Box::new(SpdManifold::new(n)),
            Self::Grassmann { k, n } => Box::new(GrassmannManifold::new(k, n)?),
            Self::Stiefel { k, n } => Box::new(StiefelManifold::new(k, n)?),
            Self::Poincare { dim, curvature } => Box::new(ConstantCurvature::new(dim, curvature)),
            Self::ConstantCurvature { dim, kappa } => Box::new(ConstantCurvature::new(dim, kappa)),
        })
    }

    /// Per-point logarithm `log_base(value)` in flat ambient coordinates.
    fn log_point(
        &self,
        base: ArrayView1<'_, f64>,
        value: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        match self {
            // #2351: the constant-curvature response chart identifies its
            // origin with the base point, so the logarithm evaluates in the
            // base-centred frame: log_0(value − base). At the origin the
            // Möbius denominator is identically 1, killing the off-origin
            // κ>0 antipodal singularity that crashed prediction for
            // ordinary sphere-patch data. This matches the criterion, which
            // scores the same centred coordinates.
            Self::ConstantCurvature { dim, kappa } => {
                let chart = ConstantCurvature::new(*dim, *kappa);
                let origin = Array1::<f64>::zeros(*dim);
                let centred = &value.to_owned() - &base;
                chart.log_map(origin.view(), centred.view())
            }
            _ => self.riemannian()?.log_map(base, value),
        }
    }

    /// Per-point exponential `exp_base(tangent)` in flat ambient coordinates.
    fn exp_point(
        &self,
        base: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        match self {
            // #2351: exact inverse of the centred logarithm above —
            // exp_0(tangent) + base. Round-trips exactly with log_point.
            Self::ConstantCurvature { dim, kappa } => {
                let chart = ConstantCurvature::new(*dim, *kappa);
                let origin = Array1::<f64>::zeros(*dim);
                let centred = chart.exp_map(origin.view(), tangent)?;
                Ok(centred + &base)
            }
            _ => self.riemannian()?.exp_map(base, tangent),
        }
    }

    /// Squared metric norm `‖v‖²_base` of a tangent at `base`. Used by the
    /// Karcher iteration's stationarity test.
    fn sq_metric_norm(
        &self,
        base: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> GeometryResult<f64> {
        let gv = self.riemannian()?.metric_product(base, v)?;
        Ok(v.dot(&gv).max(0.0))
    }

    /// First-order rounding band of `sq_norm`, the computed
    /// [`Self::sq_metric_norm`] of `v` at `base`, against the exact `vᵀG(base)v`
    /// of that same `v` (#3243). Each arm follows the arithmetic of its metric;
    /// `γ_k` is [`accumulation_growth`](gam_linalg::roundoff::accumulation_growth).
    fn sq_metric_norm_rounding_band(
        &self,
        base: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
        sq_norm: f64,
        at: &KarcherBase,
    ) -> GeometryResult<f64> {
        use gam_linalg::roundoff::accumulation_growth;
        // A conformal metric `λ²I` with `λ = 2/g` and the chart gauge `g = 1 +
        // κ‖p‖²`: `‖p‖²` is a `d`-term inner product and `κ·‖p‖²` and the sum
        // round twice more, so `g` errs by `γ_{d+2}(1 + |κ|‖p‖²)` and `λ`
        // relatively by that over `g`, plus its quotient. `λ²·Σv²` (a sum of
        // squares) and its two products carry `γ_{d+2}` relative.
        let conformal = |kappa: f64| {
            let base_sq = base.dot(&base);
            let gauge = 1.0 + kappa * base_sq;
            let lambda_relative =
                accumulation_growth(base.len() + 2) * (1.0 + kappa.abs() * base_sq) / gauge;
            (2.0 * lambda_relative + accumulation_growth(base.len() + 4)) * sq_norm
        };
        let band = match self {
            Self::Poincare { curvature, .. } => conformal(*curvature),
            Self::ConstantCurvature { kappa, .. } => conformal(*kappa),
            // The embedded metric returns `v` itself, so only `v·v`, a sum of
            // `nk` squares, rounds.
            Self::Grassmann { .. } | Self::Stiefel { k: 1, .. } => {
                accumulation_growth(v.len()) * sq_norm
            }
            Self::Stiefel { k, n } => {
                // `GΔ = Δ − ½·Y(YᵀΔ)` takes `n` products for `YᵀΔ`, `k` for
                // `Y·(YᵀΔ)`, and one subtraction: it errs by
                // `γ_{n+k+1}(|Δ| + ½|Y|(|Y|ᵀ|Δ|))` entrywise, and `Δ·GΔ` by
                // `γ_{nk}·|Δ|·|GΔ|` more.
                let y = crate::manifold::from_flat(base, *n, *k)?;
                let delta = crate::manifold::from_flat(v, *n, *k)?;
                let abs_y = y.mapv(f64::abs);
                let abs_delta = delta.mapv(f64::abs);
                let magnitude = &abs_delta + &(abs_y.dot(&abs_y.t().dot(&abs_delta)) * 0.5);
                let metric = &delta - &(y.dot(&y.t().dot(&delta)) * 0.5);
                accumulation_growth(n + k + 1) * (&abs_delta * &magnitude).sum()
                    + accumulation_growth(n * k) * (&abs_delta * &metric.mapv(f64::abs)).sum()
            }
            Self::Spd { n } => {
                // `GU = W U W` with the Gauss–Jordan `W = P⁻¹`. That inverse is
                // backward stable to `nε·max|p_ij|` per entry, so `‖ΔP‖₂ ≤
                // γ_{n²}·λ_max`, and `W` moves `tr(UWUW)` by at most `2‖P^{-1/2}ΔP
                // P^{-1/2}‖₂` of itself, `2γ_{n²}·κ(P)` relative. The two `n`-term
                // products err by `γ_{2n}|W||U||W|` entrywise, and `U·GU` by
                // `γ_{n²}·|U|·|GU|` more.
                let p = crate::manifold::from_flat(base, *n, *n)?;
                let w = crate::manifold::inverse(&p)?;
                let u = crate::manifold::from_flat(v, *n, *n)?;
                let abs_w = w.mapv(f64::abs);
                let abs_u = u.mapv(f64::abs);
                let magnitude = abs_w.dot(&abs_u).dot(&abs_w);
                let metric = w.dot(&u).dot(&w);
                2.0 * accumulation_growth(n * n) * at.distortion * sq_norm
                    + accumulation_growth(2 * n) * (&abs_u * &magnitude).sum()
                    + accumulation_growth(n * n) * (&abs_u * &metric.mapv(f64::abs)).sum()
            }
        };
        if !band.is_finite() {
            return Err(GeometryError::Singular(
                "response geometry metric norm has no finite rounding band",
            ));
        }
        Ok(band)
    }

    /// The base-point quantities that scale the rounding of every logarithm
    /// taken at `base`, read once per Karcher evaluation.
    fn karcher_base(&self, base: ArrayView1<'_, f64>) -> GeometryResult<KarcherBase> {
        match self {
            Self::Spd { n } => {
                let (evals, _) =
                    crate::manifold::symmetric_eigen(&crate::manifold::from_flat(base, *n, *n)?)?;
                let largest = evals.iter().fold(0.0_f64, |acc, &v| acc.max(v));
                let smallest = evals.iter().fold(f64::INFINITY, |acc, &v| acc.min(v));
                if !(smallest > 0.0) {
                    return Err(GeometryError::InvalidPoint("SPD eigenvalue is not positive"));
                }
                // An ambient error `E` at `P` has metric norm at most `‖E‖_F/λ_min`
                // while a tangent `V` has at least `‖V‖_F/λ_max`, so ambient
                // rounding relative to a tangent grows by `κ(P)` in the metric.
                Ok(KarcherBase {
                    defect: 0.0,
                    distortion: largest / smallest,
                })
            }
            Self::Grassmann { k, n } | Self::Stiefel { k, n } => {
                // The logarithms treat `Y` as orthonormal; a frame off by
                // `‖YᵀY − I‖_F` moves every logarithm by up to that defect per
                // unit of target magnitude.
                let y = crate::manifold::from_flat(base, *n, *k)?;
                let gram = y.t().dot(&y);
                let mut defect_sq = 0.0_f64;
                for i in 0..*k {
                    for j in 0..*k {
                        let e = gram[[i, j]] - if i == j { 1.0 } else { 0.0 };
                        defect_sq += e * e;
                    }
                }
                // The canonical Stiefel norm lies between `1/√2` and `1` of the
                // Frobenius norm the ambient arithmetic rounds in.
                let distortion = match self {
                    Self::Stiefel { k, .. } if *k > 1 => std::f64::consts::SQRT_2,
                    _ => 1.0,
                };
                Ok(KarcherBase {
                    defect: defect_sq.sqrt(),
                    distortion,
                })
            }
            // Conformal metrics scale every coordinate alike.
            Self::Poincare { .. } | Self::ConstantCurvature { .. } => Ok(KarcherBase {
                defect: 0.0,
                distortion: 1.0,
            }),
        }
    }

    /// First-order rounding band, in the metric norm at `base`, of one computed
    /// logarithm `log = log_base(value)` whose metric norm is `distance`: how far
    /// the tangent the log map returns can sit from the exact logarithm. Each arm
    /// follows the arithmetic of that manifold's logarithm; `γ_k` is
    /// [`accumulation_growth`](gam_linalg::roundoff::accumulation_growth).
    fn log_rounding_band(
        &self,
        base: ArrayView1<'_, f64>,
        value: ArrayView1<'_, f64>,
        log: ArrayView1<'_, f64>,
        distance: f64,
        at: &KarcherBase,
    ) -> GeometryResult<f64> {
        use gam_linalg::roundoff::accumulation_growth;
        let band = match self {
            Self::Grassmann { k: 1, n } | Self::Stiefel { k: 1, n } => {
                // `SphereManifold::log_map` (the projective log aligns the sign of
                // `value` first, which leaves every magnitude here unchanged):
                // `u = x − (p·x)p` is an `n`-term inner product and two operations
                // per coordinate, so it rounds by `γ_{n+2}(‖x‖₁ + |p·x|‖p‖₁)`, and
                // its direction is scaled by `θ/‖u‖ = θ/sin θ`. The chord angle `θ`,
                // `‖u‖` and that scale take at most `2n + 8` more operations. A base
                // off the unit sphere by `δ` tilts `u` by at most `δ·‖x‖₁`.
                let base_l1: f64 = base.iter().map(|v| v.abs()).sum();
                let value_l1: f64 = value.iter().map(|v| v.abs()).sum();
                let cosine = crate::manifold::dot(base, value).abs();
                let stretch = if distance > 0.0 {
                    distance / distance.sin()
                } else {
                    1.0
                };
                stretch
                    * (accumulation_growth(n + 2) * (value_l1 + cosine * base_l1)
                        + at.defect * value_l1)
                    + accumulation_growth(2 * n + 8) * distance
            }
            Self::Grassmann { k, n } => {
                // `YᵀZ` (`n`-term sums), its Gauss–Jordan inverse (backward stable
                // to `kε·max`), the normal `Z − Y(YᵀZ)`, `M = normal·(YᵀZ)⁻¹`, the
                // Gram `MᵀM` with its eigenvectors, and `U·Σ·Vᵀ`: at most
                // `n + 3k + 1` operations per entry. The normal cancels to
                // `‖sin Θ‖ ≤ d` from terms of size `‖Y‖_F + ‖Z‖_F`; the inverse
                // amplifies that by `sec θ_max` and errs by `sec²θ_max·k` times
                // `γ` itself, applied to the normal. `σ = atan(t)` has
                // `dσ/dt = cos²σ ≤ 1`, so the map from `M` to `Δ` amplifies nothing.
                let delta = crate::manifold::from_flat(log, *n, *k)?;
                let (angles_sq, _) = crate::manifold::symmetric_eigen(&delta.t().dot(&delta))?;
                let largest_angle = angles_sq
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v))
                    .sqrt();
                let cos_largest = largest_angle.cos();
                if !(cos_largest > 0.0) {
                    return Err(GeometryError::Singular(
                        "Grassmann logarithm at a principal angle of π/2 has no rounding band",
                    ));
                }
                let secant = 1.0 / cos_largest;
                let magnitude = crate::manifold::norm(base) + crate::manifold::norm(value);
                accumulation_growth(n + 3 * k + 1)
                    * (secant * magnitude + secant * secant * (*k as f64) * distance + distance)
                    + at.defect * secant * magnitude
            }
            Self::Stiefel { n, .. } => {
                // `stiefel_canonical_log` certifies its normal block inside
                // `γ_{n²+2n}‖log V‖_F`, with `‖log V‖_F ≤ √2‖Δ‖_F ≤ 2d` (the
                // canonical norm is at least `‖Δ‖_F/√2`). Its frames come from two
                // Gram–Schmidt passes over at most `n` columns (`γ_{2n²+n}` each)
                // of unit columns, and `Δ = YA + Y⊥B` is two `n`-term products.
                let magnitude = crate::manifold::norm(base) + crate::manifold::norm(value);
                accumulation_growth(n * n + 2 * n) * 2.0 * distance
                    + (accumulation_growth(2 * n * n + 2 * n) + at.defect) * magnitude
            }
            Self::Spd { n } => {
                // `P^{±1/2}` come from one symmetric eigendecomposition of `P`,
                // backward stable to `nε‖P‖₂`; in the metric at `P` that moves the
                // base by `nε·κ(P)`, and a base move of `h` moves the logarithm by at
                // most `(1 + d)·h` on this Hadamard manifold. `M = P^{-1/2}QP^{-1/2}`
                // (two `n`-term products) rounds by `γ_{2n}κ(P)‖M‖₂`, and `log M`
                // (a second eigendecomposition, `nε‖M‖₂` backward) is amplified by
                // the logarithm's divided differences, at most `1/λ_min(M)`, into
                // `κ(M) ≤ e^{√2·d}` (the eigenvalue spread of `log M` is at most
                // `√2‖log M‖_F`). `P^{1/2}·log M·P^{1/2}` rounds by `γ_{2n}κ(P)d`.
                // `√n` bounds the Frobenius norm by the spectral one.
                let spread = (std::f64::consts::SQRT_2 * distance).exp();
                accumulation_growth(4 * n)
                    * at.distortion
                    * (*n as f64).sqrt()
                    * (spread + 2.0 * (1.0 + distance))
            }
            Self::Poincare { dim, curvature } => {
                // `ConstantCurvature::log_map` with `k = −κ`, `g_q = 1 − k‖q‖²`, `s = ‖x − p‖`
                // and `D = g_p·g_x + ks²`: the direction `g_p(x − p) − ks²p` of length `s√D`
                // times `d·g_p/2`, measured by `λ_p = 2/g_p`. A gauge rounds by
                // `γ_{d+2}(1 + k‖q‖²)`. Relative to the gauges, `d` moves by at most `s/√D` and
                // the scale by twice `d`. The direction rounds by `γ_{d+5}` of its terms'
                // sizes, `s(1 + k‖p‖²)` and `ks²‖p‖`.
                let k = -curvature;
                let (base_sq, value_sq) = (base.dot(&base), value.dot(&value));
                let (base_gauge, value_gauge) = (1.0 - k * base_sq, 1.0 - k * value_sq);
                let step = &value - &base;
                let span = step.dot(&step).sqrt();
                let root = (base_gauge * value_gauge + k * span * span).sqrt();
                let gauges = accumulation_growth(dim + 2)
                    * ((1.0 + k * base_sq) / base_gauge + (1.0 + k * value_sq) / value_gauge);
                let direction = (1.0 + k * base_sq + k * span * base_sq.sqrt()) / root;
                (span / root + 2.0 * distance) * gauges
                    + accumulation_growth(dim + 6) * distance * (1.0 + direction)
            }
            Self::ConstantCurvature { dim, kappa } => {
                // The centred chart takes `ℓ = T(κr²)·(x − p)` with `r = ‖x − p‖`,
                // measured by the conformal factor `λ_p`: the difference rounds by
                // `γ₁(‖x‖ + ‖p‖)`, `κr²` by `γ_{d+1}|κ|r²`, which `T` turns into
                // `|T′|·γ_{d+1}|κ|r²`, and `T` itself and the product add `γ₄T`.
                let centred = &value.to_owned() - &base;
                let r_sq = centred.dot(&centred);
                let w = kappa * r_sq;
                let [t, t_prime, _] = crate::manifolds::constant_curvature::t_stacks3(w);
                let lambda = ConstantCurvature::new(*dim, *kappa).conformal_factor(base)?;
                let magnitude = crate::manifold::norm(base) + crate::manifold::norm(value);
                lambda
                    * accumulation_growth(dim + 6)
                    * (t.abs() * magnitude + r_sq.sqrt() * (t.abs() + (w * t_prime).abs()))
            }
        };
        if !band.is_finite() {
            return Err(GeometryError::Singular(
                "response geometry logarithm has no finite rounding band",
            ));
        }
        Ok(band)
    }
}

/// Base-point quantities scaling the rounding of the logarithms taken there:
/// the frame's orthonormality defect (Grassmann/Stiefel) and the factor by
/// which the metric can magnify ambient rounding relative to a tangent
/// (`κ(P)` for SPD, `√2` for the canonical Stiefel metric, `1` otherwise).
struct KarcherBase {
    defect: f64,
    distortion: f64,
}

/// The Karcher direction `ξ = Σ wᵢ log_p(xᵢ)` at one point, its metric norm, and
/// the rounding band of that norm.
struct KarcherState {
    xi: Array1<f64>,
    residual: f64,
    band: f64,
}

/// What a `response_geometry` label names. A response is one row of `columns` numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResponseGeometry {
    /// Unit vectors.
    Sphere { columns: usize },
    /// Compositions of positive parts in Aitchison geometry, with their centred log-ratios
    /// as tangent coordinates.
    Simplex { columns: usize },
    Curved(ResponseManifold),
}

impl ResponseGeometry {
    /// The geometry `label` names for a response of `columns` columns: a name, and its
    /// parameter in parentheses when it has one. Case and spaces do not matter.
    ///
    /// `grassmann(k=2)` and `stiefel(k=2)` need theirs. `poincare` has curvature −1 unless it
    /// says otherwise. `constant_curvature(curvature=0.5)` needs one, and
    /// [`estimate_curvature`](crate::response_curvature::estimate_curvature) finds it for
    /// responses that scatter around one point.
    pub fn parse(label: &str, columns: usize) -> Result<Self, String> {
        let label = label.trim().to_ascii_lowercase();
        let refuse = |reason: String| format!("response_geometry {label:?}: {reason}");
        let (name, given) = match label.split_once('(') {
            None => (label.as_str(), None),
            Some((name, rest)) => {
                let given = rest
                    .strip_suffix(')')
                    .and_then(|inside| inside.split_once('='))
                    .ok_or_else(|| refuse("a parameter is written (name=value)".to_string()))?;
                (name.trim_end(), Some((given.0.trim(), given.1.trim())))
            }
        };
        let parameter = match name {
            "sphere" | "simplex" | "spd" => None,
            "grassmann" | "stiefel" => Some("k"),
            "poincare" | "constant_curvature" => Some("curvature"),
            _ => {
                return Err(refuse(
                    "expected 'sphere', 'simplex', 'spd', 'grassmann(k=..)', 'stiefel(k=..)', \
                     'poincare', 'poincare(curvature=..)' or 'constant_curvature(curvature=..)'"
                        .to_string(),
                ));
            }
        };
        if let Some((key, _)) = given
            && parameter != Some(key)
        {
            return Err(refuse(match parameter {
                Some(parameter) => format!("{name} takes {parameter}, not {key:?}"),
                None => format!("{name} takes no parameter"),
            }));
        }
        if columns == 0 {
            return Err(refuse("the response has no columns".to_string()));
        }
        let value = given.map(|(_, value)| value);
        let curvature = |text: &str| {
            text.parse::<f64>()
                .ok()
                .filter(|curvature| curvature.is_finite())
                .ok_or_else(|| refuse(format!("{text:?} is not a curvature")))
        };
        Ok(match name {
            "sphere" => Self::Sphere { columns },
            "simplex" => Self::Simplex { columns },
            "spd" => {
                let n = columns.isqrt();
                if n * n != columns {
                    return Err(refuse(format!(
                        "{columns} response columns are not the entries of a square matrix"
                    )));
                }
                Self::Curved(ResponseManifold::Spd { n })
            }
            "grassmann" | "stiefel" => {
                let k = value
                    .and_then(|text| text.parse::<usize>().ok())
                    .filter(|&k| k > 0)
                    .ok_or_else(|| refuse("k is the number of columns of a frame".to_string()))?;
                let n = columns / k;
                if columns % k != 0 || k > n {
                    return Err(refuse(format!(
                        "{columns} response columns are not the entries of a matrix with {k} \
                         columns and at least as many rows"
                    )));
                }
                Self::Curved(match name {
                    "grassmann" => ResponseManifold::Grassmann { k, n },
                    _ => ResponseManifold::Stiefel { k, n },
                })
            }
            "poincare" => {
                let curvature = value.map(curvature).transpose()?.unwrap_or(-1.0);
                if curvature >= 0.0 {
                    return Err(refuse("the curvature of hyperbolic space is negative".to_string()));
                }
                Self::Curved(ResponseManifold::Poincare {
                    dim: columns,
                    curvature,
                })
            }
            _ => {
                let text = value.ok_or_else(|| {
                    refuse(
                        "name the curvature, as in constant_curvature(curvature=-1); \
                         estimate_curvature finds it for responses that scatter around one point"
                            .to_string(),
                    )
                })?;
                Self::Curved(ResponseManifold::ConstantCurvature {
                    dim: columns,
                    kappa: curvature(text)?,
                })
            }
        })
    }

    pub fn columns(&self) -> usize {
        match self {
            Self::Sphere { columns } | Self::Simplex { columns } => *columns,
            Self::Curved(manifold) => manifold.ambient_dim(),
        }
    }

    /// Where the tangent chart of the rows of `values` sits: their intrinsic mean, weighted
    /// so that it lies where the weighted mass does (#2125).
    ///
    /// A constant-curvature chart sits at the plain mean instead, whatever its curvature.
    pub fn base_point(
        &self,
        values: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<Array1<f64>, String> {
        self.require_columns("response", values.ncols())?;
        match self {
            Self::Sphere { .. } => crate::sphere::sphere_frechet_mean(values, weights).map(Array1::from),
            Self::Simplex { .. } => {
                crate::simplex::simplex_frechet_mean(values, weights).map(Array1::from)
            }
            Self::Curved(ResponseManifold::ConstantCurvature { .. }) => {
                Ok(values.t().dot(&crate::normalize_weights(values.nrows(), weights)?))
            }
            Self::Curved(manifold) => {
                response_frechet_mean(*manifold, values, weights).map_err(|error| error.to_string())
            }
        }
    }

    /// The tangent at `base` that points to each row of `values`, in the columns of the
    /// response.
    pub fn log_map(
        &self,
        values: ArrayView2<'_, f64>,
        base: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        match self {
            Self::Sphere { .. } => crate::sphere::response_sphere_log_map(values, base),
            Self::Simplex { .. } => crate::simplex::simplex_log_map(values, base),
            Self::Curved(manifold) => {
                self.each_row(values, base, |value| manifold.log_point(base, value))
            }
        }
    }

    /// The response each row of `tangents` leads to from `base`, the inverse of
    /// [`Self::log_map`].
    pub fn exp_map(
        &self,
        tangents: ArrayView2<'_, f64>,
        base: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        match self {
            Self::Sphere { .. } => crate::sphere::response_sphere_exp_map(tangents, base),
            Self::Simplex { .. } => crate::simplex::simplex_exp_map(tangents, base),
            Self::Curved(manifold) => {
                self.each_row(tangents, base, |tangent| manifold.exp_point(base, tangent))
            }
        }
    }

    /// An orthonormal basis of the tangent space at `base`.
    pub fn tangent_frame(&self, base: ArrayView1<'_, f64>) -> Result<TangentFrame, String> {
        self.require_columns("base point", base.len())?;
        let columns = self.columns();
        let frame = || -> GeometryResult<TangentFrame> {
            let (manifold, point): (Box<dyn RiemannianManifold>, _) = match self {
                Self::Sphere { .. } => {
                    (Box::new(SphereManifold::new(columns.saturating_sub(1))), base.to_owned())
                }
                // Centred log-ratios sum to zero, like the tangents of a sphere at its
                // diagonal.
                Self::Simplex { .. } => (
                    Box::new(SphereManifold::new(columns.saturating_sub(1))),
                    Array1::from_elem(columns, (columns as f64).sqrt().recip()),
                ),
                // The chart of the family has its origin at the base point (#2351).
                Self::Curved(manifold @ ResponseManifold::ConstantCurvature { .. }) => {
                    (manifold.riemannian()?, Array1::zeros(columns))
                }
                Self::Curved(manifold) => (manifold.riemannian()?, base.to_owned()),
            };
            let basis = manifold.tangent_basis(point.view())?;
            let mut dual = Array2::zeros(basis.raw_dim());
            for (tangent, mut covector) in basis.columns().into_iter().zip(dual.columns_mut()) {
                covector.assign(&manifold.metric_product(point.view(), tangent)?);
            }
            Ok(TangentFrame { basis, dual })
        };
        frame().map_err(|error| error.to_string())
    }

    fn require_columns(&self, what: &str, columns: usize) -> Result<(), String> {
        if columns == self.columns() {
            Ok(())
        } else {
            Err(format!(
                "a {what} with {columns} columns does not fit {self} with {}",
                self.columns()
            ))
        }
    }

    fn each_row(
        &self,
        rows: ArrayView2<'_, f64>,
        base: ArrayView1<'_, f64>,
        map: impl Fn(ArrayView1<'_, f64>) -> GeometryResult<Array1<f64>>,
    ) -> Result<Array2<f64>, String> {
        self.require_columns("row", rows.ncols())?;
        self.require_columns("base point", base.len())?;
        let mut out = Array2::zeros(rows.raw_dim());
        for (index, (row, mut image)) in rows.outer_iter().zip(out.outer_iter_mut()).enumerate() {
            if row.iter().any(|value| !value.is_finite()) {
                return Err(format!("row {index} is not finite"));
            }
            image.assign(&map(row).map_err(|error| format!("row {index}: {error}"))?);
        }
        Ok(out)
    }
}

/// The label [`ResponseGeometry::parse`] reads back.
impl fmt::Display for ResponseGeometry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sphere { .. } => f.write_str("sphere"),
            Self::Simplex { .. } => f.write_str("simplex"),
            Self::Curved(ResponseManifold::Spd { .. }) => f.write_str("spd"),
            Self::Curved(ResponseManifold::Grassmann { k, .. }) => write!(f, "grassmann(k={k})"),
            Self::Curved(ResponseManifold::Stiefel { k, .. }) => write!(f, "stiefel(k={k})"),
            Self::Curved(ResponseManifold::Poincare { curvature, .. }) => {
                write!(f, "poincare(curvature={curvature})")
            }
            Self::Curved(ResponseManifold::ConstantCurvature { kappa, .. }) => {
                write!(f, "constant_curvature(curvature={kappa})")
            }
        }
    }
}

/// A basis of the tangent space at a base point, orthonormal in the metric there.
///
/// A tangent is written in the columns of the response, and there are more of those than the
/// space has dimensions: one more on a sphere or a simplex, `n(n − 1)/2` more for symmetric
/// matrices. Noise that is alike in every direction lives in the space itself, so a model of
/// it works on the coordinates in this basis. Their squared length is the squared geodesic
/// distance from the base point.
#[derive(Debug, Clone)]
pub struct TangentFrame {
    /// `columns × dimension`.
    basis: Array2<f64>,
    /// The metric at the base point times `basis`.
    dual: Array2<f64>,
}

impl TangentFrame {
    pub fn dimension(&self) -> usize {
        self.basis.ncols()
    }

    /// The coordinates of the tangents in the rows of `tangents`.
    pub fn coordinates(&self, tangents: ArrayView2<'_, f64>) -> Array2<f64> {
        tangents.dot(&self.dual)
    }

    /// The tangents with these coordinates, one per row.
    pub fn tangents(&self, coordinates: ArrayView2<'_, f64>) -> Array2<f64> {
        coordinates.dot(&self.basis.t())
    }

    /// The matrix, on coordinates, of the quadratic form that `form` is on tangents.
    pub fn quadratic_form(&self, form: ArrayView2<'_, f64>) -> Array2<f64> {
        self.basis.t().dot(&form).dot(&self.basis)
    }
}

/// The Karcher direction `ξ = Σ wᵢ log_p(xᵢ) = −½ grad V` at `p` over the
/// positive-mass rows of `values`, its metric norm, and the rounding band of
/// that norm: each logarithm's own band, plus the weighted sum's at most `m`
/// roundings per coordinate magnified by the metric's distortion (the weights
/// sum to one). The norm's own rounding is relative to the residual, so it is
/// second order at the certificate `‖ξ‖_p ≤ band`.
fn karcher_state(
    manifold: ResponseManifold,
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    p: ArrayView1<'_, f64>,
) -> GeometryResult<KarcherState> {
    let at = manifold.karcher_base(p)?;
    let mut xi = Array1::<f64>::zeros(p.len());
    let mut log_bands = 0.0_f64;
    let mut log_mass = 0.0_f64;
    for (x, &weight) in values.outer_iter().zip(weights.iter()) {
        if weight == 0.0 {
            continue;
        }
        let lg = manifold.log_point(p, x)?;
        let distance = manifold.sq_metric_norm(p, lg.view())?.sqrt();
        log_bands += weight * manifold.log_rounding_band(p, x, lg.view(), distance, &at)?;
        log_mass += weight * distance;
        xi.scaled_add(weight, &lg);
    }
    let residual = manifold.sq_metric_norm(p, xi.view())?.sqrt();
    let band = log_bands
        + gam_linalg::roundoff::accumulation_growth(values.nrows()) * at.distortion * log_mass;
    Ok(KarcherState {
        xi,
        residual,
        band,
    })
}

/// The context every typed Fréchet-mean refusal carries.
const FRECHET_MEAN_CONTEXT: &str = "response geometry Fréchet mean";

/// Intrinsic (Karcher) Fréchet mean of manifold-valued responses, the default
/// base point when the user supplies none. `values` is `(n_rows, ambient)`.
///
/// This is the SPD safeguarded Karcher iteration generalised over an arbitrary
/// [`ResponseManifold`]: a Riemannian gradient descent on the weighted
/// dispersion `V(P) = Σ_i w_i ‖log_P(X_i)‖²_P` along `ξ = Σ_i w_i log_P(X_i)`
/// (`= −½ grad V`), with Karcher steps `exp_P(t·ξ)` backtracked from the unit
/// step. It runs in two phases, and each ends on its own progress rather than
/// on a budget:
///
/// 1. While `V` resolves progress, a step must lower `V` by more than the
///    rounding bands of the two dispersions it compares and pass the Armijo
///    test relaxed by them. The computed `V ≥ 0` strictly falls per step, so
///    the phase is finite.
/// 2. Once no backtracked step resolves a decrease of `V`, the residual
///    `‖ξ‖_P` carries the progress: a step is accepted when it strictly lowers
///    the residual, and a strictly decreasing sequence of doubles is finite.
///
/// The only success exit is the stationarity certificate `‖ξ‖_P ≤ β(P)`, where
/// `β` is the rounding band of `ξ`'s own evaluation ([`karcher_state`]): a
/// residual inside it is not resolved from zero. A phase-2 search that finds no
/// step lowering a residual above the band is a stall, and is refused as a typed
/// [`GeometryError::NonConvergence`] carrying the band as its tolerance. No
/// approximate point is ever returned.
///
/// Positively curved geometries additionally require the weighted support to
/// lie inside their analytic strong-convexity radius, certifying the stationary
/// point as the unique global Fréchet mean. The seed is a positive-mass sample,
/// so a support that spreads from it by twice that radius can never pass the
/// certificate (triangle inequality), and is refused before the descent runs.
/// Diffuse data return a typed error and require an explicit base instead of
/// selecting a multistart basin.
pub(crate) fn response_frechet_mean(
    manifold: ResponseManifold,
    values: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> GeometryResult<Array1<f64>> {
    let ambient = manifold.ambient_dim();
    let (m, cols) = values.dim();
    if m == 0 || cols != ambient {
        return Err(GeometryError::InvalidPoint(
            "response geometry Fréchet mean requires a non-empty value matrix with manifold ambient width",
        ));
    }
    let w = crate::normalize_weights(m, weights).map_err(|_| {
        GeometryError::InvalidPoint("response geometry Fréchet mean has invalid weights")
    })?;
    let samples: Vec<Array1<f64>> = (0..m).map(|i| values.row(i).to_owned()).collect();

    let stationarity = |p: ArrayView1<'_, f64>| karcher_state(manifold, values, w.view(), p);

    // Largest geodesic distance from `p` to a positive-mass sample.
    let support_radius = |p: ArrayView1<'_, f64>| -> GeometryResult<f64> {
        let mut radius = 0.0_f64;
        for (index, sample) in samples.iter().enumerate() {
            if w[index] == 0.0 {
                continue;
            }
            let log = manifold.log_point(p, sample.view())?;
            let distance = manifold.sq_metric_norm(p, log.view())?.sqrt();
            if !distance.is_finite() {
                return Err(GeometryError::Singular(
                    "response geometry Fréchet support radius is non-finite",
                ));
            }
            radius = radius.max(distance);
        }
        Ok(radius)
    };

    // Choose one row-order-invariant positive-mass seed: highest weight, then
    // lexicographically smallest coordinates. On a Hadamard manifold any seed
    // reaches the unique global mean. On a positively curved manifold the
    // support-ball certificate below, rather than an arbitrary number of
    // restarts, proves that the stationary point is the unique global mean.
    let mut seed_index: Option<usize> = None;
    for index in 0..m {
        if w[index] == 0.0 {
            continue;
        }
        let replace = match seed_index {
            None => true,
            Some(current) if w[index] > w[current] => true,
            Some(current) if w[index] == w[current] => {
                samples[index]
                    .iter()
                    .zip(samples[current].iter())
                    .find_map(|(&lhs, &rhs)| {
                        let order = lhs.total_cmp(&rhs);
                        (order != std::cmp::Ordering::Equal).then_some(order)
                    })
                    == Some(std::cmp::Ordering::Less)
            }
            Some(_) => false,
        };
        if replace {
            seed_index = Some(index);
        }
    }
    let seed_index = seed_index.ok_or(GeometryError::InvalidPoint(
        "response geometry Fréchet mean has no positive-weight sample",
    ))?;
    let start = manifold.exp_point(
        samples[seed_index].view(),
        Array1::<f64>::zeros(ambient).view(),
    )?;

    let uniqueness_radius = manifold.frechet_uniqueness_radius();
    if let Some(uniqueness_radius) = uniqueness_radius {
        // A certified mean lies within the uniqueness radius of every
        // positive-mass sample, the seed included, so every sample lies within
        // twice that radius of the seed.
        let seed_spread = support_radius(start.view())?;
        if seed_spread >= 2.0 * uniqueness_radius {
            return Err(GeometryError::FrechetMeanSupportNotLocalized {
                context: FRECHET_MEAN_CONTEXT,
                seed_spread,
                uniqueness_radius,
            });
        }
    }

    let (p, state) = karcher_descent(manifold, values, w.view(), start, stationarity)?;

    if let Some(uniqueness_radius) = uniqueness_radius {
        let support_radius = support_radius(p.view())?;
        if support_radius >= uniqueness_radius {
            return Err(GeometryError::FrechetMeanNotGloballyCertified {
                context: FRECHET_MEAN_CONTEXT,
                stationarity_residual: state.residual,
                tolerance: state.band,
                support_radius,
                uniqueness_radius,
            });
        }
    }

    Ok(p)
}

/// A computed weighted dispersion and the rounding band of its evaluation.
struct Dispersion {
    value: f64,
    band: f64,
}

/// Weighted dispersion `V(p) = Σ wᵢ ‖log_p(xᵢ)‖²_p` over the positive-mass rows,
/// with the first-order rounding band of its evaluation (#3243).
///
/// Each row's computed logarithm `ℓ̂` lies within `δ` of the exact one in the
/// metric at `p` ([`ResponseManifold::log_rounding_band`]), so its squared norm
/// moves by `|‖ℓ̂‖² − ‖ℓ‖²| ≤ δ(2‖ℓ̂‖ + δ)`. The computed squared norm of `ℓ̂`
/// errs by its own band ([`ResponseManifold::sq_metric_norm_rounding_band`]), and
/// the weighted sum over `m` rows takes each term through at most `m + 1`
/// roundings.
fn karcher_dispersion(
    manifold: ResponseManifold,
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    p: ArrayView1<'_, f64>,
) -> GeometryResult<Dispersion> {
    let at = manifold.karcher_base(p)?;
    let mut value = 0.0_f64;
    let mut band = 0.0_f64;
    let mut rows = 0usize;
    for (x, &weight) in values.outer_iter().zip(weights.iter()) {
        if weight == 0.0 {
            continue;
        }
        let lg = manifold.log_point(p, x)?;
        let sq_norm = manifold.sq_metric_norm(p, lg.view())?;
        let distance = sq_norm.sqrt();
        let log_band = manifold.log_rounding_band(p, x, lg.view(), distance, &at)?;
        let norm_band = manifold.sq_metric_norm_rounding_band(p, lg.view(), sq_norm, &at)?;
        value += weight * sq_norm;
        band += weight * (log_band * (2.0 * distance + log_band) + norm_band);
        rows += 1;
    }
    band += gam_linalg::roundoff::accumulation_growth(rows + 1) * value;
    Ok(Dispersion { value, band })
}

/// Whether phase 1 of [`karcher_descent`] accepts the trial dispersion `trial` at
/// step `t` from `current`, along a Karcher direction of squared norm `pred`
/// (#3243).
///
/// The trial must be resolvably below the current value, `V̂ − V̂' > B + B'`, and
/// pass the Armijo test `V̂' ≤ V̂ − 2c₁·t·pred`, the decrease `−c₁·t·gᵀd` for
/// `g = −2ξ`, relaxed by the same `B + B'`: the error two evaluations can carry
/// (Berahas, Byrd & Nocedal 2019). A step whose only shortfall is rounding is
/// never refused for it.
fn phase_one_accepts(current: &Dispersion, trial: &Dispersion, t: f64, pred: f64) -> bool {
    let bands = current.band + trial.band;
    current.value - trial.value > bands
        && trial.value <= current.value - 2.0 * constants::ARMIJO_C1 * t * pred + bands
}

/// The two-phase Karcher descent of [`response_frechet_mean`] from `start`,
/// certified by the band `stationarity` reports with each residual. Returns the
/// certified point with its state, or the typed stall.
///
/// Phase 1 judges each trial against the rounding bands `B` of the two
/// dispersions it compares ([`karcher_dispersion`], #3243). A trial is progress
/// only when its value is resolvably below the current one, `V̂ − V̂' > B + B'`,
/// and it must pass the Armijo test relaxed by the same `B + B'`, the error two
/// evaluations can carry (Berahas, Byrd & Nocedal 2019): a step whose only
/// shortfall is rounding is never refused for it.
///
/// It stops without a budget. Each accepted phase-1 step strictly lowers the
/// computed `V ≥ 0`, a double, so phase 1 is finite. Each accepted phase-2 step strictly lowers the
/// computed residual, a non-negative double, and only finitely many doubles lie
/// below the residual phase 2 starts from. Each backtracking search tries a
/// bounded number of step lengths.
fn karcher_descent(
    manifold: ResponseManifold,
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    start: Array1<f64>,
    stationarity: impl Fn(ArrayView1<'_, f64>) -> GeometryResult<KarcherState>,
) -> GeometryResult<(Array1<f64>, KarcherState)> {
    let dispersion = |p: ArrayView1<'_, f64>| karcher_dispersion(manifold, values, weights, p);
    let mut p = start;
    let mut state = stationarity(p.view())?;
    let mut current = dispersion(p.view())?;
    let mut iterations = 0usize;

    // Phase 1: Armijo-backtracked unit Karcher steps exp_p(t·ξ) that lower V by
    // a resolved amount. A step that leaves the manifold's domain (e.g. a
    // Poincaré overshoot past the ball boundary) or lands where the dispersion
    // is undefined is an INVALID trial (`Ok(None)`): shrink and retry without
    // consulting the acceptance test.
    while !(state.residual <= state.band) {
        let pred = state.residual * state.residual;
        // `trial` hands the band of the dispersion it just evaluated to `accept`,
        // which judges that same trial next.
        let trial_band = Cell::new(f64::NAN);
        let accepted = match backtracking_line_search::<_, Infallible>(
            BacktrackConfig::default(),
            |t| {
                let step = &state.xi * t;
                let Ok(cand) = manifold.exp_point(p.view(), step.view()) else {
                    return Ok(None);
                };
                let Ok(cand_dispersion) = dispersion(cand.view()) else {
                    return Ok(None);
                };
                trial_band.set(cand_dispersion.band);
                Ok(Some((cand_dispersion.value, (cand, cand_dispersion))))
            },
            |t, f_cand| {
                let trial = Dispersion {
                    value: f_cand,
                    band: trial_band.get(),
                };
                phase_one_accepts(&current, &trial, t, pred)
            },
        ) {
            Ok(result) => result,
            Err(never) => match never {},
        };
        let Some(accepted_step) = accepted else {
            break;
        };
        (p, current) = accepted_step.payload;
        state = stationarity(p.view())?;
        iterations += 1;
    }

    // Phase 2: the same steps, accepted when they strictly lower the residual.
    // A trial that rounds back onto `p` cannot, so it is contracted unevaluated.
    while !(state.residual <= state.band) {
        let residual = state.residual;
        let accepted = match backtracking_line_search::<_, Infallible>(
            BacktrackConfig::default(),
            |t| {
                let step = &state.xi * t;
                let Ok(cand) = manifold.exp_point(p.view(), step.view()) else {
                    return Ok(None);
                };
                if cand == p {
                    return Ok(None);
                }
                let Ok(cand_state) = stationarity(cand.view()) else {
                    return Ok(None);
                };
                Ok(Some((cand_state.residual, (cand, cand_state))))
            },
            |_, cand_residual| cand_residual < residual,
        ) {
            Ok(result) => result,
            Err(never) => match never {},
        };
        let Some(accepted_step) = accepted else {
            return Err(GeometryError::NonConvergence {
                context: FRECHET_MEAN_CONTEXT,
                iterations,
                residual: state.residual,
                tolerance: state.band,
            });
        };
        (p, state) = accepted_step.payload;
        iterations += 1;
    }
    Ok((p, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    fn round_trip(manifold: ResponseManifold, values: Array2<f64>) {
        let base = response_frechet_mean(manifold, values.view(), None).expect("frechet mean");
        // The six `*_round_trip_and_mean` tests used to check nothing about the
        // MEAN: exp∘log is an involution at ANY base point, so a
        // `response_frechet_mean` that returned `values.row(0)` passed all six.
        // `frechet_residual` re-derives the analytic Karcher stationarity
        // residual independently, which is the property the names claim.
        let residual = frechet_residual(manifold, values.view(), base.view());
        let band = certified_band(manifold, values.view(), base.view());
        assert!(
            residual <= 3.0 * band,
            "{manifold:?} Fréchet mean is not stationary: residual {residual:.3e} > 3 x its \
             rounding band {band:.3e}"
        );
        let geometry = ResponseGeometry::Curved(manifold);
        let tangent = geometry.log_map(values.view(), base.view()).expect("log map");
        let back = geometry.exp_map(tangent.view(), base.view()).expect("exp map");
        for row in 0..values.nrows() {
            for col in 0..values.ncols() {
                // Bound source: the ulp scale of the maps under test, NOT the
                // quality of `base` -- log then exp at the SAME base is an
                // involution however bad that base point is. Spd, Grassmann,
                // Stiefel(k=1) and Poincaré are closed form on O(1) data, so
                // their floor is a few ε ≈ 1e-15. The only iterative map
                // reached from here is the Stiefel k ≥ 2 canonical logarithm,
                // whose own inner gate is `TOL = 1.0e-13`
                // (manifolds/stiefel.rs); 1e-11 is 100× that gate. The old 1e-6
                // let a genuine 1e-8 error in exactly that k ≥ 2 logarithm --
                // which two of these six fixtures exist to guard -- pass
                // silently.
                assert!(
                    (back[[row, col]] - values[[row, col]]).abs() < 1e-11,
                    "{manifold:?} exp∘log mismatch at ({row},{col}): {} vs {}",
                    back[[row, col]],
                    values[[row, col]]
                );
            }
        }
    }

    #[test]
    fn spd_round_trip_and_mean() {
        // Three 2×2 SPD matrices, row-major flat.
        let values = array![
            [2.0, 0.0, 0.0, 1.0],
            [1.0, 0.3, 0.3, 2.0],
            [3.0, -0.5, -0.5, 1.5],
        ];
        round_trip(ResponseManifold::Spd { n: 2 }, values);
    }

    #[test]
    fn grassmann_round_trip_and_mean() {
        // Gr(1, 3): unit columns (lines through the origin), n·k = 3 flat.
        let (c1, s1) = (0.2_f64.cos(), 0.2_f64.sin());
        let (c2, s2) = (0.35_f64.cos(), 0.35_f64.sin());
        let values = array![[1.0, 0.0, 0.0], [c1, s1, 0.0], [c2, s2, 0.0],];
        round_trip(ResponseManifold::Grassmann { k: 1, n: 3 }, values);
    }

    #[test]
    fn stiefel_round_trip_and_mean() {
        // St(1, 3): unit 1-frames in ℝ³ (== sphere S²).
        let (c1, s1) = (0.2_f64.cos(), 0.2_f64.sin());
        let (c2, s2) = (0.3_f64.cos(), 0.3_f64.sin());
        let values = array![[1.0, 0.0, 0.0], [c1, s1, 0.0], [c2, 0.0, s2],];
        round_trip(ResponseManifold::Stiefel { k: 1, n: 3 }, values);
    }

    #[test]
    fn stiefel_k2_round_trip_and_mean_n_lt_2k() {
        // St(3, 2): three orthonormal 2-frames in ℝ³ clustered near [e0, e1],
        // exercising the genuine canonical-metric logarithm (k ≥ 2) through the
        // full Karcher-mean → log → exp round trip. This is the n < 2k regime
        // (n = 3 < 2k = 4) where the economical 2k-block form is rank-deficient.
        // Before the k ≥ 2 Stiefel logarithm existed this aborted in
        // Fréchet-mean init with a misleading cut-locus error (#1637).
        let (c2, s2) = (0.2_f64.cos(), 0.2_f64.sin());
        let (c1, s1) = (0.15_f64.cos(), 0.15_f64.sin());
        let values = array![
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [c2, 0.0, 0.0, 1.0, s2, 0.0],
            [1.0, 0.0, 0.0, c1, 0.0, s1],
        ];
        round_trip(ResponseManifold::Stiefel { k: 2, n: 3 }, values);
    }

    #[test]
    fn stiefel_k2_round_trip_and_mean_n_ge_2k() {
        // St(4, 2): the n ≥ 2k regime (n = 4 = 2k), clustered 2-frames in ℝ⁴.
        let (c0, s0) = (0.1_f64.cos(), 0.1_f64.sin());
        let (c1, s1) = (0.12_f64.cos(), 0.12_f64.sin());
        let values = array![
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [c0, 0.0, 0.0, 1.0, s0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, c1, 0.0, 0.0, 0.0, s1],
        ];
        round_trip(ResponseManifold::Stiefel { k: 2, n: 4 }, values);
    }

    #[test]
    fn poincare_round_trip_and_mean() {
        let values = array![[0.1, 0.2], [-0.3, 0.1], [0.2, -0.25],];
        round_trip(
            ResponseManifold::Poincare {
                dim: 2,
                curvature: -1.0,
            },
            values,
        );
    }

    /// Deterministic Fibonacci-lattice cover of S² (== `St(3,1)` == `Gr(1,3)`
    /// projectively), spread over the WHOLE sphere. This is the widely spread
    /// cloud that makes the Fréchet objective nearly flat — the #2140 trigger.
    fn fibonacci_sphere(n: usize) -> Array2<f64> {
        let mut v = Array2::<f64>::zeros((n, 3));
        let golden = std::f64::consts::PI * (1.0 + 5.0_f64.sqrt());
        for idx in 0..n {
            let i = idx as f64 + 0.5;
            let phi = (1.0 - 2.0 * i / n as f64).acos();
            let theta = golden * i;
            v[[idx, 0]] = theta.cos() * phi.sin();
            v[[idx, 1]] = theta.sin() * phi.sin();
            v[[idx, 2]] = phi.cos();
        }
        v
    }

    /// Analytic Karcher stationarity residual for a uniform-weight cloud.
    fn frechet_residual(
        manifold: ResponseManifold,
        values: ArrayView2<'_, f64>,
        p: ArrayView1<'_, f64>,
    ) -> f64 {
        let mut xi = Array1::<f64>::zeros(values.ncols());
        for row in 0..values.nrows() {
            let lg = manifold.log_point(p, values.row(row)).expect("log map");
            xi.scaled_add(1.0 / values.nrows() as f64, &lg);
        }
        manifold
            .sq_metric_norm(p, xi.view())
            .expect("metric norm")
            .sqrt()
    }

    /// The rounding band `β` the solver certifies a uniform-weight mean `p`
    /// against. Its success exit is `r̂ ≤ β` with `r̂` within `β` of the exact
    /// residual, so the exact residual is at most `2β`, and an independent
    /// re-derivation such as [`frechet_residual`], rounding within `β` of it
    /// again, is at most `3β`.
    fn certified_band(
        manifold: ResponseManifold,
        values: ArrayView2<'_, f64>,
        p: ArrayView1<'_, f64>,
    ) -> f64 {
        let uniform = Array1::from_elem(values.nrows(), 1.0 / values.nrows() as f64);
        karcher_state(manifold, values, uniform.view(), p)
            .expect("Karcher state at the mean")
            .band
    }

    #[test]
    fn successful_stiefel_k1_frechet_mean_is_analytically_stationary() {
        let inv = 1.0 / 1.01_f64.sqrt();
        let values = array![
            [1.0, 0.0, 0.0],
            [inv, 0.1 * inv, 0.0],
            [inv, 0.0, -0.1 * inv],
            [inv, -0.1 * inv, 0.0],
        ];
        let manifold = ResponseManifold::Stiefel { k: 1, n: 3 };
        let mean = response_frechet_mean(manifold, values.view(), None)
            .expect("tight sphere cloud must reach the Karcher certificate");

        assert_eq!(mean.len(), 3);
        let nrm = (mean[0] * mean[0] + mean[1] * mean[1] + mean[2] * mean[2]).sqrt();
        assert!(
            (nrm - 1.0).abs() < 1e-9,
            "mean must be unit-norm, got {nrm}"
        );
        let residual = frechet_residual(manifold, values.view(), mean.view());
        let band = certified_band(manifold, values.view(), mean.view());
        assert!(
            residual <= 3.0 * band,
            "successful mean residual {residual:.3e} exceeds 3 x its rounding band {band:.3e}"
        );
    }

    /// A cloud spread over the whole sphere can have no certified mean, and
    /// without an iteration budget it must still be refused, never certified
    /// (#2140). A certified mean lies inside the uniqueness radius `π/4` of every
    /// sample, the seed included, so every sample lies within `π/2` of the seed.
    /// On the sphere the Fibonacci cover has rows almost antipodal to any seed,
    /// so it is refused before the descent runs. The projective plane is only
    /// `π/2` across, so there the same cover descends to stationarity and is
    /// refused by the support-ball certificate.
    #[test]
    fn diffuse_sphere_cloud_is_refused_not_certified() {
        let values = fibonacci_sphere(60);
        match response_frechet_mean(ResponseManifold::Stiefel { k: 1, n: 3 }, values.view(), None)
        {
            Err(GeometryError::FrechetMeanSupportNotLocalized {
                context,
                seed_spread,
                uniqueness_radius,
            }) => {
                assert_eq!(context, "response geometry Fréchet mean");
                assert_eq!(uniqueness_radius, std::f64::consts::FRAC_PI_4);
                assert!(seed_spread >= 2.0 * uniqueness_radius);
            }
            other => panic!("expected the diffuse cloud to be refused before descent, got {other:?}"),
        }
        match response_frechet_mean(
            ResponseManifold::Grassmann { k: 1, n: 3 },
            values.view(),
            None,
        ) {
            Err(GeometryError::FrechetMeanNotGloballyCertified {
                stationarity_residual,
                tolerance,
                support_radius,
                uniqueness_radius,
                ..
            }) => {
                assert!(stationarity_residual <= tolerance);
                assert!(support_radius >= uniqueness_radius);
                assert_eq!(uniqueness_radius, std::f64::consts::FRAC_PI_4);
            }
            other => panic!("expected the diffuse projective cloud to be refused, got {other:?}"),
        }
    }

    #[test]
    fn frechet_global_uniqueness_radii_are_geometry_derived() {
        assert_eq!(
            ResponseManifold::Spd { n: 2 }.frechet_uniqueness_radius(),
            None
        );
        assert_eq!(
            ResponseManifold::Poincare {
                dim: 2,
                curvature: -1.0
            }
            .frechet_uniqueness_radius(),
            None
        );
        assert_eq!(
            ResponseManifold::Stiefel { k: 1, n: 3 }.frechet_uniqueness_radius(),
            Some(std::f64::consts::FRAC_PI_4)
        );
        assert_eq!(
            ResponseManifold::Grassmann { k: 2, n: 4 }.frechet_uniqueness_radius(),
            Some(std::f64::consts::PI / (4.0 * 2.0_f64.sqrt()))
        );
        assert_eq!(
            ResponseManifold::ConstantCurvature { dim: 2, kappa: 4.0 }.frechet_uniqueness_radius(),
            Some(std::f64::consts::PI / 8.0)
        );
        assert_eq!(
            ResponseManifold::ConstantCurvature {
                dim: 2,
                kappa: -3.0
            }
            .frechet_uniqueness_radius(),
            None
        );

        // A tight SPD cluster still converges to the unique Hadamard mean.
        let values = array![
            [2.0, 0.0, 0.0, 1.0],
            [2.1, 0.05, 0.05, 1.02],
            [1.95, -0.03, -0.03, 0.98],
        ];
        let mean = response_frechet_mean(ResponseManifold::Spd { n: 2 }, values.view(), None)
            .expect("SPD cluster must converge");
        assert!(mean.iter().all(|c| c.is_finite()));
    }

    /// Two rows 1.8 rad apart on the circle spread from either seed by more than
    /// twice the uniqueness radius `π/4`, so they are refused before descent.
    /// A three-row cloud within `π/2` of its heaviest row passes that precheck,
    /// but its mean sits 1.0065 rad from the seed, outside `π/4`: it descends to
    /// stationarity and is then refused by the support-ball certificate.
    #[test]
    fn diffuse_positive_curvature_cloud_has_typed_global_certificate_error() {
        let manifold = ResponseManifold::Stiefel { k: 1, n: 2 };
        let angle = 0.9_f64;
        let values = array![[angle.cos(), -angle.sin()], [angle.cos(), angle.sin()],];
        for cloud in [
            values.clone(),
            values.slice(ndarray::s![..;-1, ..]).to_owned(),
        ] {
            match response_frechet_mean(manifold, cloud.view(), None) {
                Err(GeometryError::FrechetMeanSupportNotLocalized {
                    seed_spread,
                    uniqueness_radius,
                    ..
                }) => {
                    assert!(seed_spread >= 2.0 * uniqueness_radius);
                    assert_eq!(uniqueness_radius, std::f64::consts::FRAC_PI_4);
                }
                other => panic!("expected the pair to be refused before descent, got {other:?}"),
            }
        }

        let angles = [0.0_f64, 1.5, 1.55];
        let weights = array![0.34, 0.33, 0.33];
        let mut cloud = Array2::<f64>::zeros((3, 2));
        for (row, angle) in angles.into_iter().enumerate() {
            cloud[[row, 0]] = angle.cos();
            cloud[[row, 1]] = angle.sin();
        }
        let reversed_weights = weights.slice(ndarray::s![..;-1]).to_owned();
        for (rows, row_weights) in [
            (cloud.clone(), weights.clone()),
            (cloud.slice(ndarray::s![..;-1, ..]).to_owned(), reversed_weights),
        ] {
            match response_frechet_mean(manifold, rows.view(), Some(row_weights.view())) {
                Err(GeometryError::FrechetMeanNotGloballyCertified {
                    stationarity_residual,
                    tolerance,
                    support_radius,
                    uniqueness_radius,
                    ..
                }) => {
                    assert!(stationarity_residual <= tolerance);
                    assert!(support_radius >= uniqueness_radius);
                    assert_eq!(uniqueness_radius, std::f64::consts::FRAC_PI_4);
                }
                other => panic!("expected diffuse-cloud certificate error, got {other:?}"),
            }
        }
    }

    #[test]
    fn tight_positive_curvature_mean_is_permutation_invariant_beyond_eight_rows() {
        let manifold = ResponseManifold::Stiefel { k: 1, n: 2 };
        let angles = [
            -0.20_f64, -0.16, -0.12, -0.08, -0.04, 0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18,
        ];
        let mut values = Array2::<f64>::zeros((angles.len(), 2));
        for (row, angle) in angles.into_iter().enumerate() {
            values[[row, 0]] = angle.cos();
            values[[row, 1]] = angle.sin();
        }
        let reversed = values.slice(ndarray::s![..;-1, ..]).to_owned();
        let direct = response_frechet_mean(manifold, values.view(), None)
            .expect("tight cloud has a certified global mean");
        let permuted = response_frechet_mean(manifold, reversed.view(), None)
            .expect("permuted tight cloud has a certified global mean");
        // Each run stops anywhere inside its own certificate, so the two may
        // differ. On the circle the dispersion is exactly quadratic in the angle
        // near a tight cloud, so the geodesic distance from a point to the mean
        // IS its exact residual, at most twice its band (see `certified_band`).
        // The two means are therefore within `2β_direct + 2β_permuted` of each
        // other along the circle, and each coordinate moves by at most the arc.
        let direct_band = certified_band(manifold, values.view(), direct.view());
        let permuted_band = certified_band(manifold, reversed.view(), permuted.view());
        let separation = 2.0 * (direct_band + permuted_band);
        assert!(
            (&direct - &permuted)
                .iter()
                .all(|value| value.abs() <= separation),
            "permuted means differ by more than {separation:.3e}: {direct} vs {permuted}"
        );
        assert!(frechet_residual(manifold, values.view(), direct.view()) <= 3.0 * direct_band);
    }

    #[test]
    fn zero_weight_cut_locus_rows_do_not_affect_mean_or_certificate() {
        let manifold = ResponseManifold::Stiefel { k: 1, n: 2 };
        let values = array![[1.0, 0.0], [-1.0, 0.0]];
        let weights = array![1.0, 0.0];
        let mean = response_frechet_mean(manifold, values.view(), Some(weights.view()))
            .expect("zero-mass cut-locus row must be ignored");
        assert!(
            (&mean - &values.row(0))
                .iter()
                .all(|value| value.abs() <= f64::EPSILON)
        );
    }

    /// `n` rows `exp_base(v)`, each coordinate of `v` an i.i.d. normal of scale
    /// `sigma/√ambient`, from a fixed seed.
    fn exp_cloud(
        manifold: ResponseManifold,
        base: ArrayView1<'_, f64>,
        n: usize,
        sigma: f64,
        seed: u64,
    ) -> Array2<f64> {
        let ambient = manifold.ambient_dim();
        let mut rng = DetNormal::new(seed);
        let mut out = Array2::<f64>::zeros((n, ambient));
        for row in 0..n {
            let tangent =
                Array1::from_shape_fn(ambient, |_| rng.normal() * sigma / (ambient as f64).sqrt());
            let value = manifold
                .exp_point(base, tangent.view())
                .expect("cloud exponential");
            out.row_mut(row).assign(&value);
        }
        out
    }

    /// A Poincaré cloud about a base at radius 0.9 has dispersion `V ≈ 9.4`,
    /// whose evaluation rounds by more than the former Armijo cushion `8ε(1 + V)`. Once
    /// `‖ξ‖²` fell into that noise, a dispersion-only descent accepted only steps
    /// of `t ≤ 1.9e-9` that left `ξ` unchanged, and it stalled at `‖ξ‖ = 2.9e-7`
    /// until its iteration budget ran out. The residual phase carries the descent
    /// on to the certificate.
    #[test]
    fn noisy_dispersion_poincare_cloud_is_certified_by_the_residual_phase() {
        let manifold = ResponseManifold::Poincare {
            dim: 5,
            curvature: -1.0,
        };
        let mut base = Array1::<f64>::zeros(5);
        base[0] = 0.9;
        let values = exp_cloud(manifold, base.view(), 100, 0.3, 1006);
        let mean = response_frechet_mean(manifold, values.view(), None)
            .expect("the residual phase certifies the mean");
        let residual = frechet_residual(manifold, values.view(), mean.view());
        let band = certified_band(manifold, values.view(), mean.view());
        assert!(
            residual <= 3.0 * band,
            "Poincaré mean residual {residual:.3e} exceeds 3 x its rounding band {band:.3e}"
        );
    }

    /// The dispersion's rounding band bounds how far two evaluations of one
    /// dispersion can differ (#3243). Summing the rows in the opposite order
    /// rounds differently, and each computed value lies within its own band of
    /// the exact one, so the two differ by at most the sum of their bands. Every
    /// metric arm is exercised at a sample of its cloud.
    ///
    /// On the Poincaré cloud whose rounding defeated the former Armijo cushion
    /// `8ε(1 + V)` (see the residual-phase test below), the derived band is
    /// larger than that cushion: a decrease the cushion called resolved could be
    /// this evaluation's own rounding.
    #[test]
    fn the_dispersion_band_bounds_a_second_evaluation_of_the_same_dispersion_3243() {
        let poincare = ResponseManifold::Poincare {
            dim: 5,
            curvature: -1.0,
        };
        let mut poincare_base = Array1::<f64>::zeros(5);
        poincare_base[0] = 0.9;
        let poincare_cloud = exp_cloud(poincare, poincare_base.view(), 100, 0.3, 1006);
        let (c1, s1) = (0.2_f64.cos(), 0.2_f64.sin());
        let (c2, s2) = (0.3_f64.cos(), 0.3_f64.sin());
        let unit_cloud = array![[1.0, 0.0, 0.0], [c1, s1, 0.0], [c2, 0.0, s2]];
        let (c3, s3) = (0.1_f64.cos(), 0.1_f64.sin());
        let (c4, s4) = (0.12_f64.cos(), 0.12_f64.sin());
        let frames = array![
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [c3, 0.0, 0.0, 1.0, s3, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, c4, 0.0, 0.0, 0.0, s4],
        ];
        let spd = array![
            [2.0, 0.0, 0.0, 1.0],
            [1.0, 0.3, 0.3, 2.0],
            [3.0, -0.5, -0.5, 1.5],
        ];
        let chart = array![[0.1, 0.2], [-0.3, 0.1], [0.2, -0.25]];
        let cases = [
            (poincare, poincare_cloud, Some(poincare_base)),
            (ResponseManifold::Grassmann { k: 1, n: 3 }, unit_cloud.clone(), None),
            (ResponseManifold::Stiefel { k: 1, n: 3 }, unit_cloud, None),
            (ResponseManifold::Stiefel { k: 2, n: 4 }, frames, None),
            (ResponseManifold::Spd { n: 2 }, spd, None),
            (ResponseManifold::ConstantCurvature { dim: 2, kappa: 0.5 }, chart, None),
        ];
        for (manifold, values, base) in cases {
            let rows = values.nrows();
            let weights = Array1::from_elem(rows, 1.0 / rows as f64);
            let base = base.unwrap_or_else(|| values.row(1).to_owned());
            let reversed = values.slice(ndarray::s![..;-1, ..]).to_owned();
            let forward = karcher_dispersion(manifold, values.view(), weights.view(), base.view())
                .expect("the dispersion evaluates");
            let backward =
                karcher_dispersion(manifold, reversed.view(), weights.view(), base.view())
                    .expect("the reversed dispersion evaluates");
            assert!(
                forward.band.is_finite() && forward.band > 0.0,
                "{manifold:?}: the dispersion band {:e} is a positive number",
                forward.band
            );
            let difference = (forward.value - backward.value).abs();
            assert!(
                difference <= forward.band + backward.band,
                "{manifold:?}: two evaluations of V = {:.17e} differ by {difference:.3e}, past \
                 their bands {:.3e} + {:.3e}",
                forward.value,
                forward.band,
                backward.band,
            );
            if manifold == poincare {
                let former_cushion = 8.0 * f64::EPSILON * (1.0 + forward.value);
                assert!(
                    forward.band > former_cushion,
                    "the Poincaré cloud's band {:.3e} must exceed the former cushion \
                     {former_cushion:.3e} (V = {:.3e}, reversed-order difference {difference:.3e})",
                    forward.band,
                    forward.value,
                );
            }
        }
    }

    /// Phase 1's acceptance, at its edges (#3243), with bands `B = B' = 1e-12`
    /// around `V̂ = 1` and unit steps:
    /// - a trial `1.5e-12` lower is inside `B + B'` and resolves nothing;
    /// - a trial `3e-12` lower is resolved, but along a direction of squared
    ///   norm `1e-6` the Armijo test promises `2c₁·1e-6`, far past it plus the
    ///   bands, so it is refused;
    /// - the same trial along a direction of squared norm `1e-12` meets the
    ///   Armijo test and is accepted;
    /// - a trial `2.1e-12` lower, whose Armijo promise is `2.5e-12`, falls short
    ///   by less than `B + B'`: the exact test refuses it, the relaxed one
    ///   accepts it.
    #[test]
    fn phase_one_accepts_only_resolved_decrease_and_relaxes_armijo_by_the_bands_3243() {
        let band = 1.0e-12;
        let current = Dispersion { value: 1.0, band };
        let trial = |decrease: f64| Dispersion {
            value: 1.0 - decrease,
            band,
        };
        assert!(
            !phase_one_accepts(&current, &trial(1.5 * band), 1.0, 1.0e-12),
            "a decrease inside the two bands resolves nothing"
        );
        assert!(
            !phase_one_accepts(&current, &trial(3.0 * band), 1.0, 1.0e-6),
            "a resolved decrease far below the Armijo promise is refused"
        );
        assert!(
            phase_one_accepts(&current, &trial(3.0 * band), 1.0, 1.0e-12),
            "a resolved decrease meeting the Armijo test is accepted"
        );
        // The relaxation: the promise exceeds the realized decrease by less than
        // the two bands, which the exact test would refuse.
        let promise = 2.5 * band / (2.0 * constants::ARMIJO_C1);
        assert!(
            2.0 * constants::ARMIJO_C1 * promise > 2.1 * band,
            "the fixture's Armijo promise must exceed a 2.1e-12 decrease"
        );
        assert!(
            phase_one_accepts(&current, &trial(2.1 * band), 1.0, promise),
            "a step whose Armijo shortfall is within the two bands is not refused for it"
        );
    }

    /// The logarithm is exact on the whole open ball, so two points far apart have their
    /// geodesic midpoint as the certified Fréchet mean: equidistant from both, to the Karcher
    /// residual and the rim's conditioning.
    #[test]
    fn the_poincare_mean_of_two_far_points_is_their_midpoint() {
        let manifold = ResponseManifold::Poincare {
            dim: 2,
            curvature: -1.0,
        };
        let gap = 1.0e-7;
        let values = array![[1.0 - gap, 0.0], [-0.5, 0.0]];
        let mean = response_frechet_mean(manifold, values.view(), None)
            .expect("a far pair has a certified mean");
        let residual = frechet_residual(manifold, values.view(), mean.view());
        let band = certified_band(manifold, values.view(), mean.view());
        assert!(
            residual <= 3.0 * band,
            "mean residual {residual:.3e} exceeds 3 x its rounding band {band:.3e}"
        );
        let ball = ConstantCurvature::new(2, -1.0);
        let distance = |row: usize| ball.distance(mean.view(), values.row(row)).expect("distance");
        let (d_far, d_near) = (distance(0), distance(1));
        assert!(d_far + d_near > 13.0, "the fixture must be a far pair: {d_far} + {d_near}");
        // On the geodesic the two logarithms are `d_far·u` and `−d_near·u`,
        // so `|d_far − d_near| = 2‖ξ‖`; each distance also reads the far
        // point's `1 − |x|` to a few `ε/gap`.
        assert!(
            (d_far - d_near).abs() <= 2.0 * 3.0 * band + 32.0 * f64::EPSILON / gap,
            "the mean is not the midpoint: d_far={d_far}, d_near={d_near}"
        );
        assert!(mean[1].abs() <= 3.0 * band, "the mean left the geodesic: {mean:?}");
    }

    /// The phase-2 stall refusal, forced. The same SPD cloud and seed are
    /// descended twice: with its derived band the descent certifies, and with
    /// the band set to zero, below the residual's own rounding floor, phase 2
    /// runs until no step strictly lowers the residual and must then refuse,
    /// typed, rather than loop or certify.
    #[test]
    fn karcher_descent_below_its_rounding_floor_refuses_by_stall() {
        let manifold = ResponseManifold::Spd { n: 2 };
        let values = array![
            [2.0, 0.0, 0.0, 1.0],
            [1.0, 0.3, 0.3, 2.0],
            [3.0, -0.5, -0.5, 1.5],
        ];
        let weights = Array1::from_elem(3, 1.0 / 3.0);
        let start = values.row(0).to_owned();
        let derived =
            |p: ArrayView1<'_, f64>| karcher_state(manifold, values.view(), weights.view(), p);
        let (mean, state) =
            karcher_descent(manifold, values.view(), weights.view(), start.clone(), derived)
                .expect("the derived band certifies this cloud");
        assert!(state.residual <= state.band);
        assert!(mean.iter().all(|value| value.is_finite()));

        let zero_band = |p: ArrayView1<'_, f64>| {
            karcher_state(manifold, values.view(), weights.view(), p)
                .map(|state| KarcherState { band: 0.0, ..state })
        };
        match karcher_descent(manifold, values.view(), weights.view(), start, zero_band) {
            Err(GeometryError::NonConvergence {
                context,
                residual,
                tolerance,
                ..
            }) => {
                assert_eq!(context, "response geometry Fréchet mean");
                assert_eq!(tolerance, 0.0);
                assert!(residual.is_finite() && residual > 0.0);
            }
            Ok((_, state)) => panic!(
                "the zero-band descent certified at residual {:.3e}",
                state.residual
            ),
            Err(other) => panic!("expected the zero-band descent to stall, got {other:?}"),
        }
    }

    #[test]
    fn a_label_names_its_geometry_for_the_columns_of_the_response() {
        let curved = ResponseGeometry::Curved;
        for (label, columns, geometry, canonical) in [
            ("sphere", 3, ResponseGeometry::Sphere { columns: 3 }, "sphere"),
            (" Simplex ", 4, ResponseGeometry::Simplex { columns: 4 }, "simplex"),
            ("spd", 9, curved(ResponseManifold::Spd { n: 3 }), "spd"),
            (
                "grassmann(k=2)",
                10,
                curved(ResponseManifold::Grassmann { k: 2, n: 5 }),
                "grassmann(k=2)",
            ),
            (
                "Stiefel ( k = 2 )",
                8,
                curved(ResponseManifold::Stiefel { k: 2, n: 4 }),
                "stiefel(k=2)",
            ),
            (
                "poincare",
                3,
                curved(ResponseManifold::Poincare {
                    dim: 3,
                    curvature: -1.0,
                }),
                "poincare(curvature=-1)",
            ),
            (
                "constant_curvature(curvature=1e-7)",
                2,
                curved(ResponseManifold::ConstantCurvature {
                    dim: 2,
                    kappa: 1.0e-7,
                }),
                "constant_curvature(curvature=0.0000001)",
            ),
        ] {
            assert_eq!(ResponseGeometry::parse(label, columns), Ok(geometry));
            assert_eq!(geometry.to_string(), canonical);
            assert_eq!(ResponseGeometry::parse(canonical, columns), Ok(geometry));
            assert_eq!(geometry.columns(), columns);
        }
    }

    /// Nothing in a label is dropped in favour of a default.
    #[test]
    fn a_label_that_names_no_geometry_of_these_columns_is_refused() {
        for (label, columns) in [
            ("hyperbolic", 3),
            ("sphere(k=1)", 3),
            ("sphere", 0),
            ("spd", 8),
            ("spd(n=3)", 9),
            ("grassmann", 10),
            ("grassmann(k=3)", 10),
            ("grassmann(k=3)", 6),
            ("stiefel(k=0)", 3),
            ("stiefel(k=1,k=2)", 2),
            ("stiefel(k=1", 3),
            ("poincare(kappa=-0.5)", 3),
            ("poincare(curvature=0.5)", 3),
            ("constant_curvature", 3),
            ("constant_curvature(curvature=flat)", 3),
            ("constant_curvature(curvature=inf)", 3),
        ] {
            let refused = ResponseGeometry::parse(label, columns);
            assert!(refused.is_err(), "{label} with {columns} columns gave {refused:?}");
        }
    }

    /// Every geometry, with a few responses near each other.
    fn responses() -> Vec<(ResponseGeometry, Array2<f64>)> {
        let unit = |rows: Array2<f64>| {
            let norms = rows.map_axis(ndarray::Axis(1), |row| row.dot(&row).sqrt());
            rows / norms.insert_axis(ndarray::Axis(1))
        };
        let around = unit(array![
            [1.0, 0.1, -0.2],
            [1.0, 0.3, 0.1],
            [1.0, -0.2, 0.05],
            [1.0, 0.05, 0.3],
        ]);
        [
            ("sphere", around.clone()),
            ("simplex", array![[0.2, 0.5, 0.3], [0.1, 0.6, 0.3], [2.0, 5.0, 4.0]]),
            (
                "spd",
                array![[2.0, 0.0, 0.0, 1.0], [1.0, 0.3, 0.3, 2.0], [3.0, -0.5, -0.5, 1.5]],
            ),
            ("grassmann(k=1)", around.clone()),
            ("stiefel(k=1)", around),
            (
                "stiefel(k=2)",
                // The first two columns of small rotations of the axes, row by row.
                array![
                    [0.1_f64.cos(), -0.1_f64.sin(), 0.1_f64.sin(), 0.1_f64.cos(), 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.2_f64.cos(), 0.0, 0.2_f64.sin()],
                    [0.15_f64.cos(), 0.0, 0.0, 1.0, 0.15_f64.sin(), 0.0],
                ],
            ),
            ("poincare", array![[0.1, 0.2], [-0.3, 0.1], [0.2, -0.25]]),
            (
                "constant_curvature(curvature=0.7)",
                array![[0.1, 0.2], [-0.3, 0.1], [0.2, -0.25]],
            ),
        ]
        .into_iter()
        .map(|(label, values)| {
            (ResponseGeometry::parse(label, values.ncols()).expect(label), values)
        })
        .collect()
    }

    /// exp after log at one base point is the identity, so what is left is the rounding of
    /// the maps: a few ε for the closed forms, and 1e-13 for the iterative canonical Stiefel
    /// logarithm of `k ≥ 2` (its inner gate).
    #[test]
    fn a_response_returns_from_its_tangent_and_its_coordinates() {
        for (geometry, values) in responses() {
            let base = geometry.base_point(values.view(), None).expect("base point");
            let tangents = geometry.log_map(values.view(), base.view()).expect("log");
            let frame = geometry.tangent_frame(base.view()).expect("frame");
            let coordinates = frame.coordinates(tangents.view());
            let back = geometry
                .exp_map(frame.tangents(coordinates.view()).view(), base.view())
                .expect("exp");
            let closed = match geometry {
                // Only the ratios of the parts count.
                ResponseGeometry::Simplex { .. } => {
                    crate::simplex::closure(values.view()).expect("closure")
                }
                _ => values,
            };
            let worst = (&back - &closed).fold(0.0_f64, |worst, gap| worst.max(gap.abs()));
            assert!(worst < 1.0e-11, "{geometry} comes back {worst:.1e} away");
        }
    }

    /// The coordinates have one entry per dimension, and their length is the distance.
    #[test]
    fn the_coordinates_measure_the_distance_from_the_base_point() {
        let dimensions = [2, 2, 3, 2, 2, 3, 2, 2];
        for ((geometry, values), dimension) in responses().into_iter().zip(dimensions) {
            let base = geometry.base_point(values.view(), None).expect("base point");
            let tangents = geometry.log_map(values.view(), base.view()).expect("log");
            let frame = geometry.tangent_frame(base.view()).expect("frame");
            assert_eq!(frame.dimension(), dimension, "{geometry}");
            let coordinates = frame.coordinates(tangents.view());
            for (row, coordinate) in coordinates.outer_iter().enumerate() {
                let distance = match geometry {
                    ResponseGeometry::Sphere { .. } => base.dot(&values.row(row)).acos(),
                    ResponseGeometry::Simplex { .. } => {
                        let tangent = tangents.row(row);
                        tangent.dot(&tangent).sqrt()
                    }
                    // In the chart of the family the base point is the origin.
                    ResponseGeometry::Curved(manifold @ ResponseManifold::ConstantCurvature { .. }) => {
                        let centred = &values.row(row) - &base;
                        let origin = Array1::zeros(centred.len());
                        let manifold = manifold.riemannian().expect("manifold");
                        manifold.distance(origin.view(), centred.view()).expect("distance")
                    }
                    ResponseGeometry::Curved(manifold) => manifold
                        .riemannian()
                        .expect("manifold")
                        .distance(base.view(), values.row(row))
                        .expect("distance"),
                };
                let length = coordinate.dot(&coordinate).sqrt();
                // acos loses half its digits near the base point.
                assert!(
                    (length - distance).abs() < 1.0e-7,
                    "{geometry} row {row}: length {length}, distance {distance}"
                );
            }
        }
    }

    #[test]
    fn ambient_dim_matches_layout() {
        assert_eq!(ResponseManifold::Spd { n: 3 }.ambient_dim(), 9);
        assert_eq!(ResponseManifold::Grassmann { k: 2, n: 5 }.ambient_dim(), 10);
        assert_eq!(ResponseManifold::Stiefel { k: 2, n: 4 }.ambient_dim(), 8);
        assert_eq!(
            ResponseManifold::Poincare {
                dim: 4,
                curvature: -1.0
            }
            .ambient_dim(),
            4
        );
    }

    /// A weight counts rows, so the base point follows the weighted mass (#2125).
    #[test]
    fn a_weighted_base_point_is_that_of_repeated_rows() {
        for (geometry, values) in responses() {
            let rows = values.nrows();
            let mut weights = Array1::ones(rows);
            weights[0] = 3.0;
            let repeated: Vec<usize> = [0, 0].into_iter().chain(0..rows).collect();
            let repeated = values.select(ndarray::Axis(0), &repeated);
            let base = |values: ArrayView2<'_, f64>, weights: Option<ArrayView1<'_, f64>>| {
                geometry.base_point(values, weights).expect("base point")
            };
            let weighted = base(values.view(), Some(weights.view()));
            let gap = |other: Array1<f64>| {
                (&weighted - &other).fold(0.0_f64, |worst, gap| worst.max(gap.abs()))
            };
            let from_repeated = gap(base(repeated.view(), None));
            assert!(from_repeated < 1.0e-9, "{geometry} is {from_repeated:.1e} away");
            assert!(gap(base(values.view(), None)) > 1.0e-3, "{geometry} ignores the weights");
        }
    }

    /// Standard normals from xorshift64* and Box–Muller.
    struct DetNormal {
        state: u64,
        spare: Option<f64>,
    }
    impl DetNormal {
        fn new(seed: u64) -> Self {
            Self {
                state: seed | 1,
                spare: None,
            }
        }
        fn u01(&mut self) -> f64 {
            // xorshift64*; take the top 53 bits as a (0,1) double.
            let mut x = self.state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.state = x;
            let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((v >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            if let Some(z) = self.spare.take() {
                return z;
            }
            // Box–Muller; `u01` draws from the open interval (0, 1), so `ln u1` is finite.
            let u1 = self.u01();
            let u2 = self.u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            self.spare = Some(r * theta.sin());
            r * theta.cos()
        }
    }
}
