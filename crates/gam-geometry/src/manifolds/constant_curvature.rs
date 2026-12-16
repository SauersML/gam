//! The spaces of constant curvature `M_κ` in one chart, with the curvature `κ` a real number
//! that can be estimated (#944).
//!
//! [`ConstantCurvature`] is the κ-stereographic model: one chart on `ℝ^d` (a ball of radius
//! `1/√−κ` when κ < 0, all of `ℝ^d` when κ ≥ 0) with the conformal metric
//!
//! ```text
//!   g_x = λ_x² · δ,        λ_x = 2 / (1 + κ‖x‖²)
//! ```
//!
//! It is the sphere of radius `1/√κ` for κ > 0 (stereographic projection, antipode
//! excluded), the Poincaré ball for κ < 0, where `d(0, y) = 2·artanh(√−κ‖y‖)/√−κ`, and flat
//! space at κ = 0. The flat member carries the metric `4δ`, Euclidean up to the isometry
//! `x ↦ 2x`, because the conformal gauge `λ_0 = 2` makes the family analytic through zero.
//!
//! # Derivatives in κ
//!
//! The functions of `u = κt²`
//!
//! ```text
//!   C(u) = Σ_m (−u)^m / (2m)!    = cos(√κ t)        | cosh(√−κ t)
//!   S(u) = Σ_m (−u)^m / (2m+1)!  = sin(√κ t)/(√κ t) | sinh(√−κ t)/(√−κ t)
//!   T(w) = Σ_m (−w)^m / (2m+1)   = atan(√w)/√w      | artanh(√−w)/√−w
//! ```
//!
//! are analytic through zero, `C` and `S` everywhere, so a distance has derivatives in κ at
//! κ = 0 as anywhere else. Their derivative stacks come from the power series near zero and
//! from the recurrences
//!
//! ```text
//!   C⁽ʲ⁺¹⁾ = −S⁽ʲ⁾/2
//!   S⁽ʲ⁺¹⁾ = (C⁽ʲ⁾ − (2j+1)·S⁽ʲ⁾) / (2u)
//!   T⁽ʲ⁺¹⁾ = (R⁽ʲ⁾ − (2j+1)·T⁽ʲ⁾) / (2w),   R(w) = 1/(1+w)
//! ```
//!
//! away from it (differentiate `2u·S′ = C − S` and `2w·T′ = R − T` j times by Leibniz).
//! [`distance_kappa_jet`] composes them with [`gam_math::jet_tower::Tower2`].

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::manifold::{GeometryError, GeometryResult, RiemannianManifold};
use gam_math::jet_tower::Tower2;

/// Branch threshold for the `C`/`S` series in `u = κt²`. The series terms
/// decay factorially; beyond `|u| = 0.5` the closed trig/hyperbolic forms are
/// well-conditioned.
///
/// Every series below is summed until a term no longer moves its sum. On the
/// series branch the ratio of consecutive terms has magnitude at most `0.25`
/// for `C`/`S` (its first step in slot 0) and below `0.54` for `T` (the first
/// step of slot 2), so the terms shrink geometrically and one fails to move
/// the sum after finitely many steps: no term count is chosen.
const CS_SERIES_U_MAX: f64 = 0.5;

/// Branch threshold for the `T` series in `w = κr²`. `T`'s series is only
/// geometric (radius 1), so the switch happens earlier than for `C`/`S`.
const T_SERIES_W_MAX: f64 = 0.25;

/// Order-≤2 derivative stack `[T, T′, T″]` (in `w`) of
/// `T(w) = atan(√w)/√w | artanh(√−w)/√−w` — the *exact* prefix the
/// second-order κ-jets consume. Defined for `w > −1`.
///
/// Each slot `j` is its own series, and the closed-form recurrence advances one slot at a
/// time.
pub(crate) fn t_stacks3(w: f64) -> [f64; 3] {
    if w.abs() <= T_SERIES_W_MAX {
        let mut t = [0.0; 3];
        for (j, slot) in t.iter_mut().enumerate() {
            // a_m = (−1)^m m!/(m−j)! w^{m−j} / (2m+1).
            let mut term = 1.0;
            for f in 1..=j {
                let fj = f as f64;
                term *= -fj * (2.0 * fj - 1.0) / (2.0 * fj + 1.0);
            }
            let mut acc = term;
            let mut m = j;
            loop {
                let mf = m as f64;
                let jf = j as f64;
                term *= -w * (mf + 1.0) * (2.0 * mf + 1.0) / ((mf + 1.0 - jf) * (2.0 * mf + 3.0));
                // On |w| ≤ T_SERIES_W_MAX the term ratio has magnitude below one
                // (see `CS_SERIES_U_MAX`), so |term| shrinks monotonically and the
                // first term too small to move `acc` ends the sum.
                let next = acc + term;
                if next == acc {
                    break;
                }
                acc = next;
                m += 1;
            }
            *slot = acc;
        }
        t
    } else {
        let t0 = if w > 0.0 {
            let r = w.sqrt();
            r.atan() / r
        } else {
            let r = (-w).sqrt();
            r.atanh() / r
        };
        let mut t = [t0, 0.0, 0.0];
        let mut r_j = 1.0 / (1.0 + w);
        for j in 0..2 {
            t[j + 1] = (r_j - (2.0 * j as f64 + 1.0) * t[j]) / (2.0 * w);
            r_j *= -((j + 1) as f64) / (1.0 + w);
        }
        t
    }
}

/// Derivative stacks `([C, C′, C″], [S, S′, S″])` in `u`: the series inside
/// `CS_SERIES_U_MAX`, the closed forms and the mutual recurrence outside.
pub(crate) fn cs_stacks3(u: f64) -> ([f64; 3], [f64; 3]) {
    if u.abs() <= CS_SERIES_U_MAX {
        let mut c = [0.0; 3];
        let mut s = [0.0; 3];
        for j in 0..3 {
            let mut term_c = 1.0;
            let mut term_s = 1.0;
            for f in 1..=j {
                let fj = f as f64;
                term_c *= -fj / ((2.0 * fj - 1.0) * (2.0 * fj));
                term_s *= -fj / ((2.0 * fj) * (2.0 * fj + 1.0));
            }
            let mut acc_c = term_c;
            let mut acc_s = term_s;
            // Independent stops for the two channels: each accumulator is
            // touched only by its own term chain, whose magnitude decreases
            // monotonically on |u| ≤ CS_SERIES_U_MAX, and ends at its first term
            // too small to move it.
            let mut done_c = false;
            let mut done_s = false;
            let mut m = j;
            while !(done_c && done_s) {
                let mf = m as f64;
                let jf = j as f64;
                if !done_c {
                    let ratio_c =
                        -u * (mf + 1.0) / ((mf + 1.0 - jf) * (2.0 * mf + 1.0) * (2.0 * mf + 2.0));
                    term_c *= ratio_c;
                    let next = acc_c + term_c;
                    if next == acc_c {
                        done_c = true;
                    } else {
                        acc_c = next;
                    }
                }
                if !done_s {
                    let ratio_s =
                        -u * (mf + 1.0) / ((mf + 1.0 - jf) * (2.0 * mf + 2.0) * (2.0 * mf + 3.0));
                    term_s *= ratio_s;
                    let next = acc_s + term_s;
                    if next == acc_s {
                        done_s = true;
                    } else {
                        acc_s = next;
                    }
                }
                m += 1;
            }
            c[j] = acc_c;
            s[j] = acc_s;
        }
        (c, s)
    } else {
        let (c0, s0) = if u > 0.0 {
            let r = u.sqrt();
            (r.cos(), r.sin() / r)
        } else {
            let r = (-u).sqrt();
            (r.cosh(), r.sinh() / r)
        };
        let mut c = [c0, 0.0, 0.0];
        let mut s = [s0, 0.0, 0.0];
        for j in 0..2 {
            s[j + 1] = (c[j] - (2.0 * j as f64 + 1.0) * s[j]) / (2.0 * u);
            c[j + 1] = -s[j] / 2.0;
        }
        (c, s)
    }
}

/// The unified constant-curvature manifold `M_κ` in the κ-stereographic
/// chart. See the module documentation for the model and conventions.
#[derive(Clone, Debug)]
pub struct ConstantCurvature {
    /// Sectional curvature κ: any real number.
    pub kappa: f64,
    /// Intrinsic (= chart = ambient) dimension.
    pub dim: usize,
}

impl ConstantCurvature {
    pub fn new(dim: usize, kappa: f64) -> Self {
        Self { kappa, dim }
    }

    fn check_len(&self, context: &'static str, got: usize) -> GeometryResult<()> {
        if got != self.dim {
            return Err(GeometryError::DimensionMismatch {
                context,
                expected: self.dim,
                got,
            });
        }
        Ok(())
    }

    /// `1 + κ‖x‖²` — the reciprocal half-conformal factor `2/λ_x`. Must be
    /// positive for the point to lie in the chart (automatic for κ ≥ 0,
    /// the open-ball constraint for κ < 0).
    fn chart_gauge(&self, x: ArrayView1<'_, f64>) -> GeometryResult<f64> {
        let xx = x.dot(&x);
        let gauge = 1.0 + self.kappa * xx;
        // `‖x‖²` is a `d`-term inner product, and `κ·‖x‖²` and the sum round twice
        // more: a gauge inside that band sits on the chart boundary to its precision.
        let band =
            gam_linalg::roundoff::accumulation_band(x.len() + 2, 1.0 + self.kappa.abs() * xx);
        if gauge <= band {
            return Err(GeometryError::InvalidPoint(
                "the point is outside the open ball ‖x‖² < −1/κ of hyperbolic space",
            ));
        }
        Ok(gauge)
    }

    /// Conformal factor λ_x = 2 / (1 + κ‖x‖²).
    pub fn conformal_factor(&self, x: ArrayView1<'_, f64>) -> GeometryResult<f64> {
        Ok(2.0 / self.chart_gauge(x)?)
    }

    /// Möbius addition `x ⊕_κ y` — the chart realization of geodesic
    /// translation. Rational in κ (hence trivially κ-differentiable):
    ///
    /// ```text
    ///   x ⊕_κ y = [(1 − 2κ⟨x,y⟩ − κ‖y‖²)·x + (1 + κ‖x‖²)·y]
    ///             / [1 − 2κ⟨x,y⟩ + κ²‖x‖²‖y‖²]
    /// ```
    ///
    /// At κ = 0 this is `x + y`; for κ < 0 it is the Möbius addition of the Poincaré ball.
    pub fn mobius_add(
        &self,
        x: ArrayView1<'_, f64>,
        y: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        let k = self.kappa;
        let xy = x.dot(&y);
        let xx = x.dot(&x);
        let yy = y.dot(&y);
        let denom = 1.0 - 2.0 * k * xy + k * k * xx * yy;
        // Three rounded terms built from `d`-term dot products: a denominator inside
        // that accumulation's rounding band is the κ > 0 antipodal singularity (the
        // one point the stereographic chart misses) to working precision.
        let denom_band = gam_linalg::roundoff::accumulation_band(
            2 * x.len() + 3,
            1.0 + (2.0 * k * xy).abs() + k * k * xx * yy,
        );
        if denom.abs() <= denom_band {
            return Err(GeometryError::Singular(
                "Möbius addition at the κ>0 antipodal point",
            ));
        }
        let a = 1.0 - 2.0 * k * xy - k * yy;
        let b = 1.0 + k * xx;
        let mut out = Array1::zeros(x.len());
        for i in 0..x.len() {
            out[i] = (a * x[i] + b * y[i]) / denom;
        }
        Ok(out)
    }

    /// `tn_κ(t) = sn(t)/cs(t)`: `tan(√κ t)/√κ`, `t`, or `tanh(√−κ t)/√−κ`.
    fn tn(&self, t: f64) -> GeometryResult<f64> {
        let root = self.kappa.abs().sqrt();
        if self.kappa == 0.0 {
            return Ok(t);
        }
        if self.kappa < 0.0 {
            return Ok((root * t).tanh() / root);
        }
        let (sin, cos) = (root * t).sin_cos();
        // The cosine to one ulp at an argument that carries three roundings.
        let band = gam_linalg::roundoff::accumulation_growth(3) * root * t + f64::EPSILON;
        if cos.abs() <= band {
            return Err(GeometryError::Singular(
                "constant-curvature exp map at a conjugate point (cos(√κ t) = 0)",
            ));
        }
        Ok(sin / cos / root)
    }

    /// The pair `(x, y)` seen through its difference `y − x`, with `g_p = 1 + κ‖p‖²`:
    ///
    /// ```text
    ///   (−x) ⊕_κ y = [g_x·(y − x) + κ‖y − x‖²·x] / D,    ‖(−x) ⊕_κ y‖ = ‖y − x‖/√D
    ///   D = 1 + 2κ⟨x,y⟩ + κ²‖x‖²‖y‖² = g_x·g_y − κ‖y − x‖²
    /// ```
    ///
    /// so near points lose no digits. The distance `2·atan(√κ‖(−x) ⊕_κ y‖)/√κ` is, for
    /// κ < 0, also `2·asinh(√−κ‖y − x‖/√(g_x·g_y))/√−κ`: far apart in the ball the argument
    /// of the `artanh` rounds to one, and this one keeps its digits. The second form of `D`
    /// adds positive terms for κ < 0; the first has the smaller terms for κ > 0.
    fn separation(
        &self,
        x: ArrayView1<'_, f64>,
        y: ArrayView1<'_, f64>,
    ) -> GeometryResult<Separation> {
        let gauges = self.chart_gauge(x)? * self.chart_gauge(y)?;
        let span_sq: f64 = x.iter().zip(y).map(|(a, b)| (b - a) * (b - a)).sum();
        let span = span_sq.sqrt();
        let root = self.kappa.abs().sqrt();
        if self.kappa < 0.0 {
            return Ok(Separation {
                span,
                denominator: gauges - self.kappa * span_sq,
                distance: 2.0 * (root * span / gauges.sqrt()).asinh() / root,
            });
        }
        let cross = 2.0 * self.kappa * x.dot(&y);
        let product = self.kappa * self.kappa * x.dot(&x) * y.dot(&y);
        let denominator = 1.0 + cross + product;
        // Three rounded terms built from `d`-term dot products: a denominator inside
        // that accumulation's rounding band is the κ > 0 antipodal singularity (the
        // one point the stereographic chart misses) to working precision.
        let band = gam_linalg::roundoff::accumulation_band(
            2 * x.len() + 3,
            1.0 + cross.abs() + product,
        );
        if denominator <= band {
            return Err(GeometryError::Singular(
                "two antipodal points of a sphere have no single geodesic between them",
            ));
        }
        let distance = if self.kappa == 0.0 {
            2.0 * span
        } else {
            2.0 * (root * span).atan2(denominator.sqrt()) / root
        };
        Ok(Separation { span, denominator, distance })
    }

    /// Gyration `gyr[a, b]v = ⊖(a ⊕ b) ⊕ (a ⊕ (b ⊕ v))` — the holonomy
    /// rotation of Möbius addition; the exact parallel-transport rotation
    /// between tangent spaces in this chart.
    fn gyration(
        &self,
        a: ArrayView1<'_, f64>,
        b: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        let bv = self.mobius_add(b, v)?;
        let abv = self.mobius_add(a, bv.view())?;
        let ab = self.mobius_add(a, b)?;
        let neg_ab = ab.mapv(|z| -z);
        self.mobius_add(neg_ab.view(), abv.view())
    }
}

/// What [`ConstantCurvature::separation`] finds: `‖y − x‖`, `D` and the geodesic distance.
struct Separation {
    span: f64,
    denominator: f64,
    distance: f64,
}

impl RiemannianManifold for ConstantCurvature {
    fn dim(&self) -> usize {
        self.dim
    }

    fn tangent_basis(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        self.check_len("constant-curvature tangent_basis point", point.len())?;
        Ok(Array2::eye(self.dim) / self.conformal_factor(point)?)
    }

    fn distance(&self, x: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>) -> GeometryResult<f64> {
        self.check_len("constant-curvature distance x", x.len())?;
        self.check_len("constant-curvature distance y", y.len())?;
        Ok(self.separation(x, y)?.distance)
    }

    /// `exp_x(v) = x ⊕_κ [ tn_κ(λ_x‖v‖/2) · v̂ ]` — exact geodesic flow.
    fn exp_map(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.check_len("constant-curvature exp point", point.len())?;
        self.check_len("constant-curvature exp tangent", tangent_vec.len())?;
        let gauge = self.chart_gauge(point)?;
        let n = tangent_vec.dot(&tangent_vec).sqrt();
        // `tn(n/gauge)/n = S/(C·gauge)` divides back by `n` exactly for any positive `n`.
        if n == 0.0 {
            return Ok(point.to_owned());
        }
        let t = n / gauge; // λ_x‖v‖/2 = ‖v‖/(1 + κ‖x‖²)
        let scale = self.tn(t)? / n;
        let step = tangent_vec.mapv(|z| z * scale);
        self.mobius_add(point, step.view())
    }

    /// The direction of `(−x) ⊕_κ y` with the length `d_κ(x, y)/λ_x`.
    fn log_map(
        &self,
        p_from: ArrayView1<'_, f64>,
        p_to: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.check_len("constant-curvature log from", p_from.len())?;
        self.check_len("constant-curvature log to", p_to.len())?;
        let Separation { span, denominator, distance } = self.separation(p_from, p_to)?;
        if span == 0.0 {
            return Ok(Array1::zeros(self.dim));
        }
        let gauge = self.chart_gauge(p_from)?;
        let bend = self.kappa * span * span;
        let scale = distance * gauge / (2.0 * span * denominator.sqrt());
        Ok(Array1::from_shape_fn(self.dim, |axis| {
            let (from, to) = (p_from[axis], p_to[axis]);
            scale * (gauge * (to - from) + bend * from)
        }))
    }

    /// Transport along the polyline rows of `point_along` by composed
    /// per-segment gyrations, rescaled by the conformal factors so the
    /// Riemannian norm is preserved exactly:
    /// `PT_{a→b}(v) = (λ_a/λ_b) · gyr[b, −a] v`.
    fn parallel_transport(
        &self,
        point_along: ArrayView2<'_, f64>,
        vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.check_len("constant-curvature transport vector", vec.len())?;
        if point_along.nrows() < 2 {
            return Ok(vec.to_owned());
        }
        let mut carried = vec.to_owned();
        for seg in 0..(point_along.nrows() - 1) {
            let a = point_along.row(seg);
            let b = point_along.row(seg + 1);
            self.check_len("constant-curvature transport waypoint", a.len())?;
            let lam_ratio = self.chart_gauge(b)? / self.chart_gauge(a)?; // λ_a/λ_b
            let neg_a = a.mapv(|z| -z);
            carried = self
                .gyration(b, neg_a.view(), carried.view())?
                .mapv(|z| z * lam_ratio);
        }
        Ok(carried)
    }

    fn metric_tensor(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        self.check_len("constant-curvature metric point", point.len())?;
        let lam = self.conformal_factor(point)?;
        Ok(Array2::eye(self.dim) * (lam * lam))
    }

    /// The conformal metric `λ_x²·I` applied to `v`: `λ_x²·v`.
    fn metric_product(
        &self,
        point: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.check_len("constant-curvature metric point", point.len())?;
        self.check_len("constant-curvature metric tangent", tangent.len())?;
        let lam = self.conformal_factor(point)?;
        let scale = lam * lam;
        Ok(tangent.mapv(|value| value * scale))
    }

    /// Conformal-metric Christoffels with `∂_i ln λ = −κ λ x_i`:
    /// `Γ^k_{ij} = δ_{ik} φ_j + δ_{jk} φ_i − δ_{ij} φ_k`.
    fn christoffel_symbols(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Vec<Array2<f64>>> {
        self.check_len("constant-curvature Christoffel point", point.len())?;
        let lam = self.conformal_factor(point)?;
        let phi: Vec<f64> = point.iter().map(|&xi| -self.kappa * lam * xi).collect();
        let d = self.dim;
        let mut out = Vec::with_capacity(d);
        for k in 0..d {
            let mut gamma_k = Array2::zeros((d, d));
            for i in 0..d {
                for j in 0..d {
                    let mut val = 0.0;
                    if i == k {
                        val += phi[j];
                    }
                    if j == k {
                        val += phi[i];
                    }
                    if i == j {
                        val -= phi[k];
                    }
                    gamma_k[[i, j]] = val;
                }
            }
            out.push(gamma_k);
        }
        Ok(out)
    }

    /// Constant by construction — the defining property of the family.
    fn sectional_curvature(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_pair: (ArrayView1<'_, f64>, ArrayView1<'_, f64>),
    ) -> GeometryResult<f64> {
        self.check_len("constant-curvature sectional point", point.len())?;
        self.check_len("constant-curvature sectional u", tangent_pair.0.len())?;
        self.check_len("constant-curvature sectional v", tangent_pair.1.len())?;
        self.chart_gauge(point)?;
        // Sectional curvature is a property of a tangent 2-PLANE: a 1-D
        // manifold has none, and a degenerate (collinear) pair spans none —
        // the space-form identity K = κ·D/D is 0/0 there, not κ. The metric
        // is conformal (λ²·g_euclid), so 2-plane degeneracy is exactly
        // Euclidean Gram degeneracy: D = ⟨u,u⟩⟨v,v⟩ − ⟨u,v⟩².
        if self.dim < 2 {
            return Err(GeometryError::Singular(
                "sectional curvature undefined below dimension 2 (no tangent 2-plane)",
            ));
        }
        let (u, v) = tangent_pair;
        let uu = u.dot(&u);
        let vv = v.dot(&v);
        let uv = u.dot(&v);
        let gram_det = uu * vv - uv * uv;
        if !(gram_det > f64::EPSILON * uu * vv) {
            return Err(GeometryError::Singular(
                "sectional curvature undefined on a degenerate (collinear or zero) tangent pair",
            ));
        }
        Ok(self.kappa)
    }

    /// Euclidean reverse-mode VJP of `y = exp_x(v)` w.r.t. BOTH `x` and `v`,
    /// returned as `(x̄, v̄)` for an incoming cotangent `ḡ = grad_output`.
    ///
    /// A curved manifold MUST NOT inherit the trait's flat identity VJP — that
    /// default is the exact Jacobian only when `exp_p(v) = p + v`, and using it
    /// on a curved member would silently return wrong reverse-mode gradients
    /// (the exact objective↔gradient-desync the trait doc warns against).
    ///
    /// This is the exact reverse-mode of the explicit `exp_map` formula
    /// `exp_x(v) = x ⊕_κ [ tn_κ(λ_x‖v‖/2) · v̂ ]` (with `mobius_add` inlined),
    /// differentiated line-for-line, so it is correct-by-construction for both
    /// arguments and matches the forward value exactly:
    ///
    /// ```text
    ///   gauge = 1 + κ‖x‖²,  n = ‖v‖,  t = n/gauge,  τ = tn_κ(t),
    ///   step = (τ/n)·v,  y = x ⊕_κ step  (Möbius),  tn′(t) = 1 + κτ².
    /// ```
    ///
    /// The reverse walks back through Möbius addition, `step = scale·v`,
    /// `scale = τ/n`, `τ = tn_κ(t)`, `t = n/gauge`, `gauge = 1 + κ‖x‖²` and
    /// `n = ‖v‖`. At `κ = 0` (doubled-gauge flat space, `exp_p(v) = p + v`)
    /// both Jacobians are the identity and the reverse reduces to `(ḡ, ḡ)`,
    /// matched by the early return. At `v = 0` the differential of `exp_x` is
    /// the identity in both slots, so we return `(ḡ, ḡ)` there too (mirroring
    /// the `n = 0` short-circuit in `exp_map`). The conjugate-point
    /// guard (`tn` errors at `cos(√κ t)=0`) and the Möbius antipodal-denominator
    /// guard propagate exactly as in the forward map.
    fn exp_map_vjp(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
        grad_output: ArrayView1<'_, f64>,
    ) -> GeometryResult<(Array1<f64>, Array1<f64>)> {
        self.check_len("constant-curvature exp_map_vjp point", point.len())?;
        self.check_len("constant-curvature exp_map_vjp tangent", tangent_vec.len())?;
        self.check_len(
            "constant-curvature exp_map_vjp grad_output",
            grad_output.len(),
        )?;
        let k = self.kappa;
        if k == 0.0 {
            // Doubled-gauge flat space: exp is the chart translation x + v, so
            // both Jacobians are the identity and the VJP is the cotangent itself.
            return Ok((grad_output.to_owned(), grad_output.to_owned()));
        }
        let d = point.len();
        let n = tangent_vec.dot(&tangent_vec).sqrt();
        if n == 0.0 {
            // At v = 0 the differential of exp_x is the identity in both slots.
            return Ok((grad_output.to_owned(), grad_output.to_owned()));
        }

        // ── Forward (mirrors `exp_map` with `mobius_add` inlined). ──────────
        let gauge = self.chart_gauge(point)?; // 1 + κ‖x‖²
        let t = n / gauge; // λ_x‖v‖/2
        let tau = self.tn(t)?; // generalized tangent (errors at conjugate point)
        let scale = tau / n;
        let step = tangent_vec.mapv(|z| z * scale);
        let p = point.dot(&step); // ⟨x, step⟩
        let xx = point.dot(&point); // ‖x‖²
        let ss = step.dot(&step); // ‖step‖²
        let a = 1.0 - 2.0 * k * p - k * ss;
        let b = 1.0 + k * xx; // = gauge
        let denom = 1.0 - 2.0 * k * p + k * k * xx * ss;
        // Same antipodal test as `mobius_add`: the denominator's rounding band.
        let denom_band = gam_linalg::roundoff::accumulation_band(
            2 * point.len() + 3,
            1.0 + (2.0 * k * p).abs() + k * k * xx * ss,
        );
        if denom.abs() <= denom_band {
            return Err(GeometryError::Singular(
                "Möbius addition at the κ>0 antipodal point",
            ));
        }
        let mut y = Array1::zeros(d);
        for i in 0..d {
            y[i] = (a * point[i] + b * step[i]) / denom;
        }

        // ── Reverse. ────────────────────────────────────────────────────────
        let g = grad_output;
        let yx = g.dot(&point); // ḡ·x
        let ys = g.dot(&step); // ḡ·step
        let yy = g.dot(&y); // ḡ·y
        let inv_d = 1.0 / denom;

        // Möbius VJP into x (holding step) and into step (holding x).
        let mut x_bar = Array1::zeros(d);
        let mut step_bar = Array1::zeros(d);
        for j in 0..d {
            x_bar[j] = (-2.0 * k * step[j] * yx + a * g[j] + 2.0 * k * point[j] * ys) * inv_d
                - yy * (-2.0 * k * step[j] + 2.0 * k * k * point[j] * ss) * inv_d;
            step_bar[j] = ((-2.0 * k * point[j] - 2.0 * k * step[j]) * yx + b * g[j]) * inv_d
                - yy * (-2.0 * k * point[j] + 2.0 * k * k * xx * step[j]) * inv_d;
        }

        // step = scale·v  ⇒  scale_bar = step̄·v,  v̄ += scale·step̄.
        let scale_bar = step_bar.dot(&tangent_vec);
        let mut v_bar = step_bar.mapv(|z| z * scale);

        // scale = τ/n  ⇒  τ_bar = scale_bar/n,  n_bar = −scale_bar·τ/n² = −scale_bar·scale/n,
        // formed without n², which underflows long before n does.
        let tau_bar = scale_bar / n;
        let mut n_bar = -scale_bar * scale / n;

        // τ = tn_κ(t),  tn′(t) = 1 + κτ²  ⇒  t_bar = τ_bar·(1 + κτ²).
        let t_bar = tau_bar * (1.0 + k * tau * tau);

        // t = n/gauge  ⇒  n_bar += t_bar/gauge,  gauge_bar = −t_bar·n/gauge².
        n_bar += t_bar / gauge;
        let gauge_bar = -t_bar * n / (gauge * gauge);

        // gauge = 1 + κ‖x‖²  ⇒  x̄ += gauge_bar·2κ·x.
        for j in 0..d {
            x_bar[j] += gauge_bar * 2.0 * k * point[j];
        }

        // n = ‖v‖  ⇒  v̄ += n_bar·v/n.
        for j in 0..d {
            v_bar[j] += n_bar * tangent_vec[j] / n;
        }

        Ok((x_bar, v_bar))
    }
}

type KJet = Tower2<1>;

/// `(d, ∂d/∂κ, ∂²d/∂κ²)` of the geodesic distance `d = 2‖y − x‖·D^{−1/2}·T(κ‖y − x‖²/D)`, where
/// only `κ` and `D = 1 + 2κ⟨x,y⟩ + κ²‖x‖²‖y‖²` move.
pub fn distance_kappa_jet(
    manifold: &ConstantCurvature,
    x: ArrayView1<'_, f64>,
    y: ArrayView1<'_, f64>,
) -> GeometryResult<(f64, f64, f64)> {
    manifold.check_len("constant-curvature distance-jet x", x.len())?;
    manifold.check_len("constant-curvature distance-jet y", y.len())?;
    let Separation { span, denominator, distance } = manifold.separation(x, y)?;
    let squares = x.dot(&x) * y.dot(&y);
    let mut d = KJet::constant(denominator);
    d.g[0] = 2.0 * (x.dot(&y) + manifold.kappa * squares);
    d.h[0][0] = 2.0 * squares;
    let inverse = 1.0 / denominator;
    let root = inverse.sqrt();
    let reciprocal = d.compose_unary([inverse, -inverse * inverse, 2.0 * inverse.powi(3)]);
    let argument = KJet::variable(manifold.kappa, 0) * reciprocal * (span * span);
    let jet = d.compose_unary([
        root,
        -0.5 * root * inverse,
        0.75 * root * inverse * inverse,
    ]) * argument.compose_unary(t_stacks3(argument.v));
    Ok((distance, 2.0 * span * jet.g[0], 2.0 * span * jet.h[0][0]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// `metric_product` is the conformal metric `λ_x²·I` applied. The dense
    /// tensor's product `Σ_j (λ²·δ_ij)·v_j` rounds only in `λ·λ` and `λ²·v_i`
    /// (the products with `1` and `0` and the additions of exact zeros are
    /// exact), and the matrix-free `v_i·(λ·λ)` in the same two operations, so the
    /// two agree exactly on both curvature signs and at the removable κ = 0.
    #[test]
    fn metric_product_is_the_conformal_metric_applied() {
        let x = array![0.25, -0.1, 0.3];
        let v = array![0.15, 0.2, -0.4];
        for &kappa in &[-1.7, -0.6, 0.0, 0.8, 2.3] {
            let m = ConstantCurvature::new(3, kappa);
            let dense = m.metric_tensor(x.view()).expect("metric tensor").dot(&v);
            let product = m
                .metric_product(x.view(), v.view())
                .expect("metric product");
            assert_eq!(
                dense, product,
                "κ = {kappa}: dense {dense} != matrix-free {product}"
            );
        }
    }

    /// Slot 0 is the closed form and each later slot the derivative of the one before it, on
    /// both sides of zero and of the switch from the series to the closed forms.
    #[test]
    fn the_stacks_are_the_functions_and_their_derivatives() {
        let trigonometric = |u: f64| {
            let r = u.abs().sqrt();
            if u > 0.0 { (r.cos(), r.sin() / r) } else { (r.cosh(), r.sinh() / r) }
        };
        let arctangent = |w: f64| {
            let r = w.abs().sqrt();
            if w > 0.0 { r.atan() / r } else { r.atanh() / r }
        };
        let h = 1.0e-5;
        let is_near = |name: &str, at: f64, got: f64, want: f64, bound: f64| {
            assert!((got - want).abs() <= bound, "{name} at {at}: {got} is not {want}");
        };
        for u in [-9.0, -0.51, -0.49, -0.1, 1.0e-3, 0.3, 0.49, 0.51, 2.0] {
            let (c, s) = cs_stacks3(u);
            let (cosine, sine) = trigonometric(u);
            is_near("C", u, c[0], cosine, 1.0e-14 * cosine.abs().max(1.0));
            is_near("S", u, s[0], sine, 1.0e-14 * sine.abs().max(1.0));
            let ((c_hi, s_hi), (c_lo, s_lo)) = (cs_stacks3(u + h), cs_stacks3(u - h));
            for j in 0..2 {
                is_near("C′", u, c[j + 1], (c_hi[j] - c_lo[j]) / (2.0 * h), 1.0e-9);
                is_near("S′", u, s[j + 1], (s_hi[j] - s_lo[j]) / (2.0 * h), 1.0e-9);
            }
        }
        for w in [-0.8, -0.26, -0.24, -0.1, 1.0e-3, 0.24, 0.26, 3.0] {
            let t = t_stacks3(w);
            is_near("T", w, t[0], arctangent(w), 1.0e-14 * t[0]);
            let (hi, lo) = (t_stacks3(w + h), t_stacks3(w - h));
            for j in 0..2 {
                let bound = 1.0e-8 * t[j + 1].abs().max(1.0);
                is_near("T′", w, t[j + 1], (hi[j] - lo[j]) / (2.0 * h), bound);
            }
        }
    }

    /// On a line through the origin the tangent addition formula gives the distance from
    /// `r₂ − r₁` alone: `(2/√κ)·atan(√κ(r₂ − r₁)/(1 + κr₁r₂))`, with `artanh` for κ < 0. Near
    /// points used to lose digits like `ε/|r₂ − r₁|` (#514).
    #[test]
    fn near_points_keep_every_digit_of_their_distance() {
        for kappa in [-8.0_f64, -1.0, 0.0, 2.0] {
            let m = ConstantCurvature::new(1, kappa);
            let root = kappa.abs().sqrt();
            for (r1, r2) in [
                (0.1, 0.3),
                (-0.2, 0.15),
                (0.3, 0.3 + 1.0e-5),
                (0.3, 0.3 + 1.0e-9),
                (0.3, 0.3 + 1.0e-13),
            ] {
                let tangent = (r2 - r1) / (1.0 + kappa * r1 * r2);
                let exact = if kappa > 0.0 {
                    2.0 * (root * tangent).atan() / root
                } else if kappa < 0.0 {
                    2.0 * (root * tangent).atanh() / root
                } else {
                    2.0 * tangent
                };
                let got = m.distance(array![r1].view(), array![r2].view()).expect("distance");
                assert!(
                    (got - exact).abs() <= 1.0e-14 * exact,
                    "κ = {kappa}, {r1} to {r2}: {got:e} is not {exact:e}"
                );
            }
        }
    }

    /// The logarithm of a near point is its difference to first order, and a point is at
    /// distance exactly zero from itself (#239).
    #[test]
    fn the_logarithm_of_a_near_point_is_the_difference() {
        let x = array![0.3, -0.1, 0.2];
        for kappa in [-3.0, -1.0, 0.0, 1.5] {
            let m = ConstantCurvature::new(3, kappa);
            assert_eq!(m.distance(x.view(), x.view()).expect("distance"), 0.0);
            assert_eq!(m.log_map(x.view(), x.view()).expect("log"), Array1::<f64>::zeros(3));
            let y = &x + &array![1.0e-10, -2.0e-10, 5.0e-11];
            let log = m.log_map(x.view(), y.view()).expect("log");
            for axis in 0..3 {
                let step = y[axis] - x[axis];
                assert!(
                    (log[axis] - step).abs() <= 1.0e-8 * step.abs(),
                    "κ = {kappa}, axis {axis}: {} is not {step}",
                    log[axis]
                );
            }
        }
    }

    /// `exp` travels the whole length it is given, `d(0, exp_0(v)) = 2‖v‖`, as far as the
    /// ball's coordinates can show it, and a longer one ends on the rim, not in a NaN.
    #[test]
    fn a_long_hyperbolic_step_is_not_shortened() {
        for kappa in [-1.0_f64, -0.25, -4.0] {
            let m = ConstantCurvature::new(2, kappa);
            let root = (-kappa).sqrt();
            let origin = array![0.0, 0.0];
            let direction = array![0.6, -0.8];
            for length in [0.5, 6.0, 9.0] {
                let v = &direction * (length / root);
                let y = m.exp_map(origin.view(), v.view()).expect("exp");
                let reached = root * m.distance(origin.view(), y.view()).expect("distance");
                // `1 − √−κ‖y‖ = 2/(1 + e^{2·length})` is read to a few ulps of one.
                let band = 16.0 * f64::EPSILON * (2.0 * length).exp();
                assert!(
                    (reached - 2.0 * length).abs() <= band,
                    "κ = {kappa}: a step of {} reached {reached}",
                    2.0 * length
                );
            }
            let far = m.exp_map(origin.view(), (&direction * 1.0e4).view()).expect("exp");
            assert!((root * far.dot(&far).sqrt() - 1.0).abs() <= 1.0e-15, "κ = {kappa}: {far}");
        }
    }

    /// Points close to the rim are far apart: `d(−r, r) = 2·ln((1 + r)/(1 − r))` at κ = −1.
    #[test]
    fn far_points_keep_the_digits_the_coordinates_hold() {
        let m = ConstantCurvature::new(1, -1.0);
        for gap in [1.0e-3_f64, 1.0e-6, 1.0e-9] {
            let r = 1.0 - gap;
            let exact = 2.0 * ((1.0 + r) / (1.0 - r)).ln();
            let got = m.distance(array![r].view(), array![-r].view()).expect("distance");
            assert!(
                (got - exact).abs() <= 16.0 * f64::EPSILON / gap,
                "gap {gap:e}: {got} is not {exact}"
            );
        }
    }

    /// Closed-form pins at the three classical members. κ = −1 reproduces
    /// the Poincaré radial isometry d(0, y) = 2·artanh‖y‖; κ = +1 the stereographic unit sphere
    /// d(0, y) = 2·atan‖y‖; κ = 0 flat space in the doubled gauge,
    /// d = 2‖x − y‖ with exp/log the plain chart translation.
    #[test]
    fn classical_members_match_closed_forms() {
        let y: ndarray::Array1<f64> = array![0.3, -0.2, 0.1];
        let origin: ndarray::Array1<f64> = array![0.0, 0.0, 0.0];
        let r: f64 = y.dot(&y).sqrt();

        let hyper = ConstantCurvature::new(3, -1.0);
        let d = hyper.distance(origin.view(), y.view()).expect("hyper d");
        assert!((d - 2.0 * r.atanh()).abs() <= 1e-14, "poincare radial: {d}");

        let sphere = ConstantCurvature::new(3, 1.0);
        let d = sphere.distance(origin.view(), y.view()).expect("sphere d");
        assert!((d - 2.0 * r.atan()).abs() <= 1e-14, "sphere radial: {d}");

        let flat = ConstantCurvature::new(3, 0.0);
        let x = array![0.4, 0.1, -0.7];
        let d = flat.distance(x.view(), y.view()).expect("flat d");
        let diff = (&y - &x).dot(&(&y - &x)).sqrt();
        assert!((d - 2.0 * diff).abs() <= 1e-14, "flat doubled gauge: {d}");
        let v = array![0.2, -0.5, 0.3];
        let e = flat.exp_map(x.view(), v.view()).expect("flat exp");
        for i in 0..3 {
            assert!(
                (e[i] - (x[i] + v[i])).abs() <= 1e-14,
                "flat exp is translation"
            );
        }
        let l = flat.log_map(x.view(), y.view()).expect("flat log");
        for i in 0..3 {
            assert!(
                (l[i] - (y[i] - x[i])).abs() <= 1e-14,
                "flat log is difference"
            );
        }
    }

    /// Geodesic self-consistency at non-classical κ, off the origin:
    /// d(x, exp_x(v)) equals the Riemannian tangent norm λ_x‖v‖, and
    /// log_x inverts exp_x. This is the chart-free content of the family.
    #[test]
    fn exp_log_distance_are_mutually_consistent_across_kappa() {
        let x = array![0.25, -0.1];
        let v = array![0.15, 0.2];
        for &kappa in &[-1.7, -0.6, -1e-7, 0.0, 1e-7, 0.8, 2.3] {
            let m = ConstantCurvature::new(2, kappa);
            let lam = m.conformal_factor(x.view()).expect("lambda");
            let y = m.exp_map(x.view(), v.view()).expect("exp");
            let d = m.distance(x.view(), y.view()).expect("dist");
            let want = lam * v.dot(&v).sqrt();
            assert!(
                (d - want).abs() <= 1e-12 * want.max(1.0),
                "κ={kappa}: d(x, exp_x v) = {d}, λ_x‖v‖ = {want}"
            );
            let back = m.log_map(x.view(), y.view()).expect("log");
            for i in 0..2 {
                assert!(
                    (back[i] - v[i]).abs() <= 1e-11,
                    "κ={kappa}: log∘exp ≠ id at [{i}]: {} vs {}",
                    back[i],
                    v[i]
                );
            }
        }
    }

    /// Parallel transport is a linear isometry: the Riemannian norm
    /// λ‖·‖ is preserved along the polyline, at every sign of κ.
    #[test]
    fn parallel_transport_preserves_riemannian_norm() {
        let path = ndarray::arr2(&[[0.05, 0.1], [0.2, -0.15], [-0.1, 0.25]]);
        let v = array![0.3, -0.4];
        for &kappa in &[-1.2, 0.0, 1.4] {
            let m = ConstantCurvature::new(2, kappa);
            let out = m.parallel_transport(path.view(), v.view()).expect("pt");
            let lam_a = m.conformal_factor(path.row(0)).expect("λ_a");
            let lam_b = m.conformal_factor(path.row(2)).expect("λ_b");
            let n_in = lam_a * v.dot(&v).sqrt();
            let n_out = lam_b * out.dot(&out).sqrt();
            assert!(
                (n_in - n_out).abs() <= 1e-11 * n_in.max(1.0),
                "κ={kappa}: transport norm {n_out} vs {n_in}"
            );
        }
    }

    /// The analytic Euclidean reverse-mode VJP of `exp_map` (w.r.t. BOTH the
    /// base point and the tangent) matches central finite differences of the
    /// forward map, at every sign of κ and across the series branch. For each
    /// coordinate j: `x̄_fd[j] = ḡ·(exp(x+h e_j,v) − exp(x−h e_j,v))/(2h)` and
    /// likewise `v̄_fd[j]`. The tangent is kept small enough that the geodesic
    /// stays before the conjugate point (`‖v‖·conformal_factor(x)/2 < π/√κ`)
    /// for κ > 0, well inside the chart for κ < 0.
    #[test]
    fn exp_map_vjp_matches_finite_differences() {
        let h = 1e-6;
        let cases: &[(
            ndarray::Array1<f64>,
            ndarray::Array1<f64>,
            ndarray::Array1<f64>,
        )] = &[
            (array![0.2, -0.1], array![0.12, 0.08], array![1.0, -0.5]),
            (array![-0.15, 0.22], array![-0.05, 0.11], array![0.3, 0.7]),
        ];
        for &kappa in &[-1.3, -0.3, 0.0, 0.4, 1.1] {
            let m = ConstantCurvature::new(2, kappa);
            for (x, v, g) in cases {
                let d = x.len();
                let (x_bar, v_bar) = m
                    .exp_map_vjp(x.view(), v.view(), g.view())
                    .expect("exp_map_vjp");
                for j in 0..d {
                    // x̄_fd[j] = ḡ · ∂exp/∂x_j.
                    let mut xp = x.clone();
                    xp[j] += h;
                    let mut xn = x.clone();
                    xn[j] -= h;
                    let ep = m.exp_map(xp.view(), v.view()).expect("exp x+");
                    let en = m.exp_map(xn.view(), v.view()).expect("exp x-");
                    let xbar_fd = g.dot(&(&ep - &en)) / (2.0 * h);
                    assert!(
                        (x_bar[j] - xbar_fd).abs() <= 1e-5 * x_bar[j].abs().max(1.0),
                        "κ={kappa}: x̄[{j}] analytic {} fd {xbar_fd}",
                        x_bar[j]
                    );

                    // v̄_fd[j] = ḡ · ∂exp/∂v_j.
                    let mut vp = v.clone();
                    vp[j] += h;
                    let mut vn = v.clone();
                    vn[j] -= h;
                    let ep = m.exp_map(x.view(), vp.view()).expect("exp v+");
                    let en = m.exp_map(x.view(), vn.view()).expect("exp v-");
                    let vbar_fd = g.dot(&(&ep - &en)) / (2.0 * h);
                    assert!(
                        (v_bar[j] - vbar_fd).abs() <= 1e-5 * v_bar[j].abs().max(1.0),
                        "κ={kappa}: v̄[{j}] analytic {} fd {vbar_fd}",
                        v_bar[j]
                    );
                }
            }
        }
    }

    /// Sectional curvature is κ — the family's defining identity, exposed
    /// through the trait so curvature-consuming code needs no special case.
    #[test]
    fn sectional_curvature_is_kappa() {
        let m = ConstantCurvature::new(3, -0.37);
        let p = array![0.1, 0.0, -0.2];
        let u = array![1.0, 0.0, 0.0];
        let v = array![0.0, 1.0, 0.0];
        let k = m
            .sectional_curvature(p.view(), (u.view(), v.view()))
            .expect("sectional");
        assert!((k + 0.37).abs() <= 1e-15);
    }

    /// The closed-form conformal Christoffels (`∂_i ln λ = −κλx_i`) must equal
    /// the Levi-Civita symbols rebuilt from a finite difference of
    /// `metric_tensor` alone:
    /// `Γ^k_{ij} = ½ Σ_l g^{kl}(∂_i g_{jl} + ∂_j g_{il} − ∂_l g_{ij})`.
    /// This pins the analytic `christoffel_symbols` against the metric it is
    /// supposed to be the connection of — independent of the `∂ln λ` algebra —
    /// at every sign of κ.
    #[test]
    fn christoffel_matches_fd_of_metric() {
        let d = 2usize;
        let x = array![0.22, -0.13];
        let h = 1e-5;
        for &kappa in &[-1.4, -0.5, 0.0, 0.7, 1.9] {
            let m = ConstantCurvature::new(d, kappa);
            // Inverse of the conformal metric g = λ²δ is g^{-1} = λ^{-2}δ.
            let lam = m.conformal_factor(x.view()).expect("λ");
            let g_inv_diag = 1.0 / (lam * lam);
            // ∂_a g_{ij} via central FD of metric_tensor (dg[a][[i,j]]).
            let mut dg: Vec<Array2<f64>> = Vec::with_capacity(d);
            for a in 0..d {
                let mut xp = x.clone();
                xp[a] += h;
                let mut xn = x.clone();
                xn[a] -= h;
                let gp = m.metric_tensor(xp.view()).expect("g+");
                let gn = m.metric_tensor(xn.view()).expect("g-");
                dg.push((&gp - &gn).mapv(|v| v / (2.0 * h)));
            }
            let gamma = m.christoffel_symbols(x.view()).expect("Γ");
            for k in 0..d {
                for i in 0..d {
                    for j in 0..d {
                        // g^{kl} is diagonal, so only l = k contributes.
                        let expected =
                            0.5 * g_inv_diag * (dg[i][[j, k]] + dg[j][[i, k]] - dg[k][[i, j]]);
                        assert!(
                            (gamma[k][[i, j]] - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                            "κ={kappa}: Γ^{k}_{{{i}{j}}} analytic {} vs FD-metric {expected}",
                            gamma[k][[i, j]]
                        );
                    }
                }
            }
        }
    }
}
