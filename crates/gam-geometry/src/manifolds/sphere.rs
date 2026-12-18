use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, fast_atv, fast_av, fast_xt_diag_x};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::manifold::{
    GeometryError, GeometryResult, RiemannianManifold, check_len, dot, identity, norm,
};
use crate::normalize_weights;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SphereManifold {
    intrinsic_dim: usize,
}

impl SphereManifold {
    pub const fn new(intrinsic_dim: usize) -> Self {
        Self { intrinsic_dim }
    }

    /// Refuse a point that is not on the unit sphere, where `v − p(pᵀv)` is not even tangent.
    /// `exp_map` and `exp_map_vjp` do without this check: they accept any nonzero ambient `point`,
    /// so that finite differences can step off the sphere.
    ///
    /// The band is the widest `|‖p‖² − 1|` an f64 normalization leaves
    /// ([`unit_normalization_band`](gam_math::roundoff::unit_normalization_band)); see
    /// [`GeometryError::PointOffUnitSphere`].
    fn require_unit(&self, point: ArrayView1<'_, f64>) -> GeometryResult<()> {
        let n2 = dot(point, point);
        let squared_norm_defect = (n2 - 1.0).abs();
        let band = gam_math::roundoff::unit_normalization_band(point.len());
        if !(squared_norm_defect <= band) {
            return Err(GeometryError::PointOffUnitSphere {
                context: "sphere operation",
                squared_norm_defect,
                band,
            });
        }
        Ok(())
    }

    /// The geodesic `cos θ·p + (sin θ/θ)·ξ` in ambient coordinates, with
    /// `ξ = v − (p·v)p` and `θ = ‖ξ‖`, before `exp_map` normalizes it.
    fn ambient_geodesic(point: ArrayView1<'_, f64>, tangent_vec: ArrayView1<'_, f64>) -> Array1<f64> {
        let c = dot(point, tangent_vec);
        let xi = &tangent_vec.to_owned() - &(point.to_owned() * c);
        let theta = norm(xi.view());
        if Self::geodesic_is_small_angle(theta) {
            // The small-angle form of the geodesic below, see `geodesic_is_small_angle`.
            return &point + &xi;
        }
        point.to_owned() * theta.cos() + xi * (theta.sin() / theta)
    }

    /// Whether the geodesic `cos θ·p + (sin θ/θ)·ξ` equals `p + ξ` to rounding. The corrections are
    /// `θ²/2` in `cos θ` and `θ²/6` in `sin θ/θ`, so both factors round to within `u = ε/2` of 1
    /// once `θ² ≤ ε`. `exp_map` and `exp_map_vjp` branch on this one predicate, so the value and
    /// its adjoint switch at the same θ.
    fn geodesic_is_small_angle(theta: f64) -> bool {
        theta * theta <= f64::EPSILON
    }
}

impl RiemannianManifold for SphereManifold {
    fn dim(&self) -> usize {
        self.intrinsic_dim
    }

    fn ambient_dim(&self) -> usize {
        self.intrinsic_dim + 1
    }

    fn tangent_basis(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        let m = self.ambient_dim();
        check_len("Sphere point", point.len(), m)?;
        self.require_unit(point)?;
        let mut anchor = 0usize;
        let mut max_abs = 0.0;
        for i in 0..m {
            if point[i].abs() > max_abs {
                max_abs = point[i].abs();
                anchor = i;
            }
        }
        let sign = if point[anchor] >= 0.0 { 1.0 } else { -1.0 };
        let mut u = point.to_owned() * sign;
        u[anchor] -= 1.0;
        let u_nrm = norm(u.view());
        let mut basis = Array2::<f64>::zeros((m, self.intrinsic_dim));
        // `u` differs from `sign·p` only in its anchor entry, one subtraction of
        // magnitude at most `|p_anchor| + 1`; with its `m`-term norm it rounds by
        // at most `γ_{m+1}·(|p_anchor| + 1)`, so a smaller `u` is `p` on its axis.
        if u_nrm <= gam_linalg::roundoff::accumulation_growth(m + 1) * (max_abs + 1.0) {
            let mut col = 0usize;
            for row in 0..m {
                if row != anchor {
                    basis[[row, col]] = 1.0;
                    col += 1;
                }
            }
            return Ok(basis);
        }
        u /= u_nrm;
        let mut col = 0usize;
        for j in 0..m {
            if j == anchor {
                continue;
            }
            let coef = 2.0 * u[j];
            for i in 0..m {
                basis[[i, col]] = -coef * u[i];
            }
            basis[[j, col]] += 1.0;
            col += 1;
        }
        Ok(basis)
    }

    fn exp_map(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        let m = self.ambient_dim();
        check_len("Sphere point", point.len(), m)?;
        check_len("Sphere tangent", tangent_vec.len(), m)?;
        // `point` need not satisfy ‖p‖ = 1: `exp_map_vjp` differentiates this map in raw ambient
        // coordinates, so it must stay smooth off the sphere. With `c = p·v` the tangent component
        // is `ξ = v − c·p`, the orthogonal projection only when ‖p‖ = 1.
        //
        // At a unit `p` the geodesic has norm 1 in exact arithmetic. Normalizing it keeps every
        // output inside the band of `require_unit`, so long iterations cannot drift off the sphere
        // one rounding per step.
        let geodesic = Self::ambient_geodesic(point, tangent_vec);
        let length = norm(geodesic.view());
        if !(length > 0.0 && length.is_finite()) {
            return Err(GeometryError::Singular(
                "sphere exponential of a point whose ambient geodesic has no direction",
            ));
        }
        Ok(geodesic / length)
    }

    fn log_map(
        &self,
        p_from: ArrayView1<'_, f64>,
        p_to: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        let m = self.ambient_dim();
        check_len("Sphere source", p_from.len(), m)?;
        check_len("Sphere target", p_to.len(), m)?;
        self.require_unit(p_from)?;
        self.require_unit(p_to)?;
        let c = dot(p_from, p_to).clamp(-1.0, 1.0);
        // The length is θ = 2·arcsin(‖p − q‖/2), not acos(p·q). For near points the product,
        // 1 − ‖p − q‖²/2, saturates at 1, and acos turns its rounding into a relative error of
        // about ε/θ² in θ. The chord comes straight from the coordinates, accurate to about 1e-12.
        let mut chord_sq = 0.0_f64;
        for i in 0..m {
            let d = p_to[i] - p_from[i];
            chord_sq += d * d;
        }
        let theta = 2.0 * (0.5 * chord_sq.sqrt()).min(1.0).asin();
        if theta == 0.0 {
            return Ok(Array1::<f64>::zeros(m));
        }
        let mut u = &p_to - &(p_from.to_owned() * c);
        let u_nrm = norm(u.view());
        // `u = p_to − (p_from·p_to)·p_from` is an m-term inner product and one
        // subtraction per coordinate, so its rounding is at most
        // `γ_{m+2}·(‖p_to‖₁ + |c|·‖p_from‖₁)` in ℓ1, which bounds it in ℓ2 too.
        let p_from_l1: f64 = p_from.iter().map(|v| v.abs()).sum();
        let p_to_l1: f64 = p_to.iter().map(|v| v.abs()).sum();
        let resolution = gam_linalg::roundoff::accumulation_growth(m + 2)
            * (p_to_l1 + c.abs() * p_from_l1);
        if !(u_nrm > resolution) {
            if c > 0.0 {
                // p_to coincides with p_from to rounding.
                return Ok(Array1::<f64>::zeros(m));
            }
            // p_to is the antipode of p_from, where the logarithm is multivalued: every unit
            // u ⟂ p_from satisfies Exp_{p_from}(πu) = −p_from. There is no single answer.
            return Err(GeometryError::Singular(
                "sphere log map is undefined at the antipode (cut locus)",
            ));
        }
        u *= theta / u_nrm;
        Ok(u)
    }

    fn metric_tensor(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        check_len("Sphere metric point", point.len(), self.ambient_dim())?;
        self.require_unit(point)?;
        Ok(identity(self.ambient_dim()))
    }

    /// Induced metric: `G·v = v` at a unit base point.
    fn metric_product(
        &self,
        point: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("Sphere metric point", point.len(), self.ambient_dim())?;
        check_len("Sphere metric tangent", tangent.len(), self.ambient_dim())?;
        self.require_unit(point)?;
        Ok(tangent.to_owned())
    }

    fn project_tangent(
        &self,
        point: ArrayView1<'_, f64>,
        vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("Sphere projection point", point.len(), self.ambient_dim())?;
        check_len("Sphere projection vector", vec.len(), self.ambient_dim())?;
        self.require_unit(point)?;
        Ok(vec.to_owned() - &(point.to_owned() * dot(point, vec)))
    }

    fn exp_map_vjp(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
        grad_output: ArrayView1<'_, f64>,
    ) -> GeometryResult<(Array1<f64>, Array1<f64>)> {
        let m = self.ambient_dim();
        check_len("Sphere exp_map_vjp point", point.len(), m)?;
        check_len("Sphere exp_map_vjp tangent", tangent_vec.len(), m)?;
        check_len("Sphere exp_map_vjp grad", grad_output.len(), m)?;
        // No `require_unit`: this is the adjoint of [`exp_map`](Self::exp_map), which accepts any
        // nonzero ambient `point`, and the `c(1 − ‖p‖²)` terms below keep it exact there.
        //
        // `exp_map` returns `y = ỹ/‖ỹ‖` with `ỹ` the ambient geodesic. The normalization pulls a
        // cotangent back to `(g − y(y·g))/‖ỹ‖` on `ỹ`, and the closed form below pulls that back
        // through the geodesic.
        let geodesic = Self::ambient_geodesic(point, tangent_vec);
        let length = norm(geodesic.view());
        if !(length > 0.0 && length.is_finite()) {
            return Err(GeometryError::Singular(
                "sphere exponential of a point whose ambient geodesic has no direction",
            ));
        }
        let unit = &geodesic / length;
        let radial = dot(unit.view(), grad_output);
        let geodesic_cotangent = (&grad_output.to_owned() - &(&unit * radial)) / length;

        let c = dot(point, tangent_vec); // p · v
        let xi = &tangent_vec.to_owned() - &(point.to_owned() * c);
        let theta = norm(xi.view());
        let g = geodesic_cotangent.view();
        let p = point;
        let v = tangent_vec;

        // The small-angle form is `y = p + xi` with `xi = v − c p`, so
        //   dy/dv = I − p pᵀ,             dy/dp = (1 − c) I − p vᵀ,
        //   grad_v = g − p (p·g),         grad_p = (1 − c) g − v (p·g),
        // the theta → 0 limit of the general branch: the VJP is continuous at the switch.
        if Self::geodesic_is_small_angle(theta) {
            let p_dot_g = dot(p, g);
            let grad_v = &g.to_owned() - &(p.to_owned() * p_dot_g);
            let grad_p = &(&g.to_owned() * (1.0 - c)) - &(v.to_owned() * p_dot_g);
            return Ok((grad_p, grad_v));
        }

        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let g_fn = sin_t / theta; // g(theta) = sin(theta)/theta
        // g'(theta)
        let g_prime = (theta * cos_t - sin_t) / (theta * theta);

        // For any ambient `p`, with
        //   c = p·v,  n2 = ‖p‖²,  xi = v − c p,  theta = ‖xi‖,
        //   y = cos(theta) p + g(theta) xi,
        // and xi·p = c(1 − n2), the pullbacks of a cotangent `g` are
        //   grad_v = alpha * w_v + g_fn (g − p (p·g)),
        //   grad_p = cos(theta) g + alpha * w_p − g_fn (c g + v (p·g)),
        // where
        //   alpha = −sin(theta)(p·g) + g'(theta)(xi·g),
        //   w_v   = (xi − c(1 − n2) p) / theta,
        //   w_p   = −(c xi + c(1 − n2) v) / theta.
        // At a unit p the `c(1 − n2)` terms vanish.
        let n2 = dot(p, p);
        let p_dot_g = dot(p, g);
        let xi_dot_g = dot(xi.view(), g);
        let alpha = -sin_t * p_dot_g + g_prime * xi_dot_g;
        let cn = c * (1.0 - n2);

        let w_v = (&xi - &(p.to_owned() * cn)) / theta;
        let g_perp = &g.to_owned() - &(p.to_owned() * p_dot_g);
        let grad_v = &(&w_v * alpha) + &(&g_perp * g_fn);

        let w_p = (&(&xi * c) + &(v.to_owned() * cn)) / (-theta);
        let p_term = &(g.to_owned() * c) + &(v.to_owned() * p_dot_g);
        let grad_p = &(&(&w_p * alpha) + &(g.to_owned() * cos_t)) - &(&p_term * g_fn);

        Ok((grad_p, grad_v))
    }
}

pub(crate) fn validate_sphere_matrix(values: ArrayView2<'_, f64>) -> Result<(), String> {
    let (n, d) = values.dim();
    if n == 0 || d < 2 {
        return Err(
            "spherical values must have at least one row and at least two columns".to_string(),
        );
    }
    if let Some(((row, col), value)) = values.indexed_iter().find(|(_, v)| !v.is_finite()) {
        return Err(format!(
            "spherical values must contain only finite values; got {value} at ({row}, {col})"
        ));
    }
    Ok(())
}

/// The rows of `values` as points on the unit sphere, each unit-norm within the band an f64
/// normalization leaves. That is the entry rule of `SphereManifold`, so `"sphere"` and
/// `stiefel(k=1)` accept the same data. A row off the sphere is refused with its defect.
pub(crate) fn require_unit_sphere_rows(values: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
    validate_sphere_matrix(values)?;
    let band = gam_math::roundoff::unit_normalization_band(values.ncols());
    for (row, point) in values.outer_iter().enumerate() {
        let squared_norm_defect = (dot(point, point) - 1.0).abs();
        if !(squared_norm_defect <= band) {
            return Err(format!(
                "spherical row {row} is not unit-norm in f64: |‖y‖² − 1| = \
                 {squared_norm_defect:.3e} exceeds {band:.3e}, the widest an f64 normalization \
                 leaves it; normalize each row in f64 before passing it, e.g. y / ‖y‖"
            ));
        }
    }
    Ok(values.to_owned())
}

/// Logarithm of each row of `values` at one `base`, in ambient tangent coordinates.
///
/// # Errors
///
/// When a row or the base is not unit-norm (`require_unit_sphere_rows`), or a row is antipodal to
/// the base.
pub fn response_sphere_log_map(
    values: ArrayView2<'_, f64>,
    base: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, String> {
    let y = require_unit_sphere_rows(values)?;
    let base2 = Array2::from_shape_fn((1, base.len()), |(_, j)| base[j]);
    let b_mat = require_unit_sphere_rows(base2.view())?;
    let (n, d) = y.dim();
    if d != b_mat.ncols() {
        return Err("spherical values and base point have different dimensions".to_string());
    }
    let dots = fast_av(&y, &b_mat.row(0));
    let mut out = Array2::<f64>::zeros((n, d));
    let base_l1: f64 = b_mat.row(0).iter().map(|v| v.abs()).sum();
    // `u = q − (p·q)·p` is a d-term inner product and one subtraction per
    // coordinate, so its rounding is at most `γ_{d+2}·(‖q‖₁ + |p·q|·‖p‖₁)` in
    // ℓ1, which bounds it in ℓ2 too.
    let growth = gam_linalg::roundoff::accumulation_growth(d + 2);
    for row in 0..n {
        let mut dot = dots[row];
        dot = dot.clamp(-1.0, 1.0);
        // θ = atan2(‖u‖, p·q) with u = q − (p·q)p and ‖u‖ = sin θ. For near points p·q rounds to
        // 1.0 and acos would turn a distance of about 1e-9 into 0, while ‖u‖ comes straight from
        // the coordinates.
        let mut s_sq = 0.0_f64;
        let mut row_l1 = 0.0_f64;
        for col in 0..d {
            let uc = y[[row, col]] - dot * b_mat[[0, col]];
            s_sq += uc * uc;
            row_l1 += y[[row, col]].abs();
        }
        let s = s_sq.sqrt();
        if !(s > growth * (row_l1 + dot.abs() * base_l1)) {
            // The direction is inside its rounding band. Opposite `base` that is the antipode;
            // beside `base` the row coincides with it and its logarithm is zero.
            if dot < 0.0 {
                return Err("spherical log map is undefined at antipodal points".to_string());
            }
            for col in 0..d {
                out[[row, col]] = 0.0;
            }
        } else {
            let scale = s.atan2(dot) / s;
            for col in 0..d {
                out[[row, col]] = (y[[row, col]] - dot * b_mat[[0, col]]) * scale;
            }
        }
    }
    Ok(out)
}

/// Exponential of each tangent row at one unit-norm `base`: `cos(r)·p + (sin r / r)·z`, with `z`
/// the component of the tangent orthogonal to `p` and `r = ‖z‖`, normalized.
pub fn response_sphere_exp_map(
    tangent: ArrayView2<'_, f64>,
    base: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, String> {
    let base2 = Array2::from_shape_fn((1, base.len()), |(_, j)| base[j]);
    let b_mat = require_unit_sphere_rows(base2.view())?;
    let (n, d) = tangent.dim();
    if d != b_mat.ncols() {
        return Err("spherical tangent and base point have different dimensions".to_string());
    }
    if !tangent.iter().all(|v| v.is_finite()) {
        return Err("spherical tangent must contain only finite values".to_string());
    }
    let radials = fast_av(&tangent, &b_mat.row(0));
    let mut out = Array2::<f64>::zeros((n, d));
    for row in 0..n {
        let radial = radials[row];
        let mut z = vec![0.0_f64; d];
        let mut r_sq = 0.0_f64;
        for col in 0..d {
            let v = tangent[[row, col]] - radial * b_mat[[0, col]];
            z[col] = v;
            r_sq += v * v;
        }
        let r = r_sq.sqrt();
        let mut norm_sq = 0.0_f64;
        if r == 0.0 {
            for col in 0..d {
                let v = b_mat[[0, col]] + z[col];
                out[[row, col]] = v;
                norm_sq += v * v;
            }
        } else {
            let cos_r = r.cos();
            let sin_scale = r.sin() / r;
            for col in 0..d {
                let v = cos_r * b_mat[[0, col]] + sin_scale * z[col];
                out[[row, col]] = v;
                norm_sq += v * v;
            }
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err("spherical exponential map produced a non-finite point".to_string());
        }
        for col in 0..d {
            out[[row, col]] /= norm;
        }
    }
    Ok(out)
}

fn sphere_orthogonal_unit(vector: ArrayView1<'_, f64>) -> Result<Array1<f64>, String> {
    let mut min_index = 0;
    let mut min_abs = vector[0].abs();
    for (index, value) in vector.iter().enumerate().skip(1) {
        let candidate = value.abs();
        if candidate < min_abs {
            min_abs = candidate;
            min_index = index;
        }
    }
    let axis_dot = vector[min_index];
    let mut tangent = Array1::<f64>::zeros(vector.len());
    tangent[min_index] = 1.0;
    for col in 0..vector.len() {
        tangent[col] -= axis_dot * vector[col];
    }
    let tangent_norm = norm(tangent.view());
    if tangent_norm <= 0.0 {
        return Err("cannot construct a tangent direction for the spherical mean".to_string());
    }
    Ok(tangent.mapv(|v| v / tangent_norm))
}

fn sphere_mean_candidates(
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<Vec<Array1<f64>>, String> {
    let mut candidates: Vec<Array1<f64>> = Vec::new();
    // Weighted extrinsic mean `Σ wᵢ pᵢ = Pᵀ w`.
    let extrinsic = fast_atv(&values, &weights);
    let ex_norm = norm(extrinsic.view());
    if ex_norm > 0.0 {
        candidates.push(extrinsic.mapv(|v| v / ex_norm));
    }
    let moment = sphere_second_moment(values, weights);
    if let Some(unit) = sphere_dominant_axis(moment.view()) {
        candidates.push(unit.clone());
        candidates.push(unit.mapv(|x| -x));
    }
    // The dominant eigenvector of `M` lies where the data are spread. For points balanced around
    // a great circle (an equilateral triangle on the equator) the extrinsic mean is zero and the
    // descent from a dominant axis ends at a data point, while the Fréchet mean is on the axis
    // ORTHOGONAL to the spread, the eigenvector of the smallest eigenvalue. So every eigenvector
    // is a seed, with both signs; the caller keeps the lowest objective.
    for axis in sphere_eigenbasis(moment.view()) {
        let nrm = norm(axis.view());
        if nrm > 0.0 {
            let unit = axis.mapv(|x| x / nrm);
            candidates.push(unit.clone());
            candidates.push(unit.mapv(|x| -x));
        }
    }
    Ok(candidates)
}

/// Orthonormal eigenbasis of a symmetric PSD matrix, its null space included. A decomposition that
/// fails contributes no seeds; the extrinsic mean remains one.
fn sphere_eigenbasis(moment: ArrayView2<'_, f64>) -> Vec<Array1<f64>> {
    sphere_moment_eigensystem(moment)
        .map(|system| {
            system
                .1
                .columns()
                .into_iter()
                .map(|column| column.to_owned())
                .collect()
        })
        .unwrap_or_default()
}

/// Eigenvalues and eigenvectors of a moment matrix, or `None` if the decomposition fails.
fn sphere_moment_eigensystem(moment: ArrayView2<'_, f64>) -> Option<(Array1<f64>, Array2<f64>)> {
    moment.eigh(Side::Lower).ok()
}

/// The weighted second-moment matrix `M = Σ wᵢ pᵢ pᵢᵀ = Pᵀ diag(w) P`.
fn sphere_second_moment(values: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>) -> Array2<f64> {
    fast_xt_diag_x(&values, &weights)
}

/// Eigenvector of the largest eigenvalue of a symmetric PSD matrix, or `None` when that eigenvalue
/// is not positive.
fn sphere_dominant_axis(moment: ArrayView2<'_, f64>) -> Option<Array1<f64>> {
    let (values, vectors) = sphere_moment_eigensystem(moment)?;
    if values.is_empty() {
        return None;
    }
    let mut top = 0usize;
    for index in 1..values.len() {
        if values[index] > values[top] {
            top = index;
        }
    }
    if !(values[top] > 0.0) {
        return None;
    }
    Some(vectors.column(top).to_owned())
}

/// One minimizer of a Fréchet problem that has many.
///
/// When the second-moment matrix `M = Σ wᵢ pᵢ pᵢᵀ` has its mass along one axis `a` (equal weights
/// on `{e1, −e1}`), every point of the great subsphere orthogonal to `a` minimizes
/// `Σ wᵢ d(μ, pᵢ)²`, and no iteration can converge to a unique one. This picks one that the inputs
/// determine: of the coordinate axes the one LEAST aligned with the data (smallest `M[k,k]`, then
/// lowest `k`), projected on the complement of `a` and normalized.
///
/// `None` only when no such direction exists.
fn sphere_equatorial_minimizer(
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Option<Array1<f64>> {
    let (_, d) = values.dim();
    if d == 0 {
        return None;
    }
    let moment = sphere_second_moment(values, weights);
    let axis = sphere_dominant_axis(moment.view())?;
    let mut best_k = 0usize;
    let mut best_diag = moment[[0, 0]];
    for k in 1..d {
        let diag = moment[[k, k]];
        if diag < best_diag {
            best_diag = diag;
            best_k = k;
        }
    }
    let mut cand = Array1::<f64>::zeros(d);
    cand[best_k] = 1.0;
    let proj = dot(cand.view(), axis.view());
    for col in 0..d {
        cand[col] -= proj * axis[col];
    }
    let nrm = norm(cand.view());
    if nrm > 0.0 {
        return Some(cand.mapv(|x| x / nrm));
    }
    // `e_{best_k}` is parallel to `axis`: take the first coordinate axis that is not.
    for k in 0..d {
        let mut c = Array1::<f64>::zeros(d);
        c[k] = 1.0;
        let p = dot(c.view(), axis.view());
        for col in 0..d {
            c[col] -= p * axis[col];
        }
        let n = norm(c.view());
        if n > 0.0 {
            return Some(c.mapv(|x| x / n));
        }
    }
    None
}

/// The weighted spherical log step `Σ w·θ·u/‖u‖` at `base`, with its rounding band: an ℓ1 bound,
/// hence an ℓ2 bound, on how far the computed step can sit from the exact one.
///
/// A row adds its direction's rounding `resolution/‖u‖` times `w·θ`, plus `γ_{n+2d+8}·√d·w·θ` for
/// forming `θ`, `‖u‖`, the scale and the row sum (`‖û‖₁ ≤ √d`). A row skipped because it coincides
/// with `base` adds the `w·θ` it leaves out.
fn sphere_weighted_log_step(
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    base: ArrayView1<'_, f64>,
) -> Result<(Array1<f64>, f64), String> {
    let d = base.len();
    let n = values.nrows();
    let base_l1: f64 = base.iter().map(|b| b.abs()).sum();
    // The rounding of the tangent component, as in `SphereManifold::log_map`.
    let growth = gam_linalg::roundoff::accumulation_growth(d + 2);
    let formation =
        gam_linalg::roundoff::accumulation_growth(n + 2 * d + 8) * (d as f64).sqrt();
    let mut step = Array1::<f64>::zeros(d);
    let mut band = 0.0_f64;
    let mut tangent = Array1::<f64>::zeros(d);
    for row in 0..n {
        let mut dot_value = 0.0_f64;
        let mut chord_sq = 0.0_f64;
        let mut row_l1 = 0.0_f64;
        for col in 0..d {
            dot_value += values[[row, col]] * base[col];
            let diff = values[[row, col]] - base[col];
            chord_sq += diff * diff;
            row_l1 += values[[row, col]].abs();
        }
        let dot_value = dot_value.clamp(-1.0, 1.0);
        // Chord form, as in `SphereManifold::log_map`.
        let theta = 2.0 * (0.5 * chord_sq.sqrt()).min(1.0).asin();
        // A row of weight zero pulls nowhere, not even from the antipode, where it has no
        // direction.
        if theta == 0.0 || weights[row] == 0.0 {
            continue;
        }
        for col in 0..d {
            tangent[col] = values[[row, col]] - dot_value * base[col];
        }
        let tangent_norm = norm(tangent.view());
        let resolution = growth * (row_l1 + dot_value.abs() * base_l1);
        if !(tangent_norm > resolution) {
            // The antipode, or a row that coincides with `base` to rounding.
            if dot_value < 0.0 {
                return Err("spherical log map is undefined at antipodal points".to_string());
            }
            band += weights[row].abs() * theta;
            continue;
        }
        // `θ·û` with `û = u/‖u‖`: the stable magnitude `‖u‖` stands in for `sin θ`.
        let scale = theta / tangent_norm;
        for col in 0..d {
            step[col] += weights[row] * tangent[col] * scale;
        }
        band += weights[row].abs() * theta * (resolution / tangent_norm + formation);
    }
    Ok((step, band))
}

fn sphere_exp_single(
    tangent: ArrayView1<'_, f64>,
    base: ArrayView1<'_, f64>,
) -> Result<Array1<f64>, String> {
    let mut radial = 0.0_f64;
    for i in 0..base.len() {
        radial += tangent[i] * base[i];
    }
    let mut z = Array1::<f64>::zeros(base.len());
    for col in 0..base.len() {
        z[col] = tangent[col] - radial * base[col];
    }
    let r = norm(z.view());
    let mut out = Array1::<f64>::zeros(base.len());
    if r == 0.0 {
        for col in 0..base.len() {
            out[col] = base[col] + z[col];
        }
    } else {
        let cos_r = r.cos();
        let sin_scale = r.sin() / r;
        for col in 0..base.len() {
            out[col] = cos_r * base[col] + sin_scale * z[col];
        }
    }
    let out_norm = norm(out.view());
    if !out_norm.is_finite() || out_norm <= 0.0 {
        return Err("spherical exponential map produced a non-finite point".to_string());
    }
    Ok(out.mapv(|v| v / out_norm))
}

fn sphere_frechet_objective(
    values: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    base: ArrayView1<'_, f64>,
) -> f64 {
    let mut obj = 0.0_f64;
    for row in 0..values.nrows() {
        // Chord form, as in `SphereManifold::log_map`: rows collapse onto the base here.
        let mut chord_sq = 0.0_f64;
        for col in 0..base.len() {
            let d = values[[row, col]] - base[col];
            chord_sq += d * d;
        }
        let theta = 2.0 * (0.5 * chord_sq.sqrt()).min(1.0).asin();
        obj += weights[row] * theta * theta;
    }
    obj
}

pub fn sphere_frechet_mean(
    points: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Vec<f64>, String> {
    let y = require_unit_sphere_rows(points)?;
    let w = normalize_weights(y.nrows(), weights)?;
    let mut candidates = sphere_mean_candidates(y.view(), w.view())?;
    if candidates.is_empty() {
        candidates.push(sphere_orthogonal_unit(y.row(0))?);
    }
    let mut best_mu: Option<Array1<f64>> = None;
    let mut best_obj = f64::INFINITY;
    let mut antipodal_refusal = false;
    for candidate in candidates {
        let mut mu = candidate;
        // Step until the step is inside its rounding band, which certifies that `mu` is
        // stationary. A step that stops shrinking above the band refuses the seed.
        let mut previous_norm = f64::INFINITY;
        let certified = loop {
            let (step, band) = match sphere_weighted_log_step(y.view(), w.view(), mu.view()) {
                Ok(pair) => pair,
                Err(_) => {
                    antipodal_refusal = true;
                    break false;
                }
            };
            let step_norm = norm(step.view());
            if step_norm <= band {
                break true;
            }
            if !(step_norm < previous_norm) {
                break false;
            }
            previous_norm = step_norm;
            mu = sphere_exp_single(step.view(), mu.view())?;
        };
        if !certified {
            continue;
        }
        let obj = sphere_frechet_objective(y.view(), w.view(), mu.view());
        if obj < best_obj {
            best_obj = obj;
            best_mu = Some(mu);
        }
    }
    if let Some(mu) = best_mu {
        return Ok(mu.to_vec());
    }
    if !antipodal_refusal {
        return Err(
            "spherical Fréchet mean: no seed reached a step inside its own rounding band"
                .to_string(),
        );
    }
    // No seed was certified, and an antipode blocked one: the data are degenerate (equal weights
    // on {e1, −e1}, whose minimizers are the whole orthogonal equator). Return one minimizer.
    if let Some(mu) = sphere_equatorial_minimizer(y.view(), w.view()) {
        return Ok(mu.to_vec());
    }
    Err("spherical Fréchet mean is not identifiable for these points".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Every point of the equator between two opposite points is as near to them; the mean is
    /// the one towards the coordinate axis the data use least.
    #[test]
    fn antipodal_pair_returns_deterministic_equatorial_minimizer() {
        let values = array![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let mean = sphere_frechet_mean(values.view(), None).expect("a minimizer");
        assert_eq!(mean.len(), 3);
        for (axis, expected) in [0.0, 1.0, 0.0].into_iter().enumerate() {
            assert!((mean[axis] - expected).abs() < 1e-9, "expected +e2, got {mean:?}");
        }
    }

    #[test]
    fn a_direction_opposite_the_base_has_no_logarithm() {
        let base = ndarray::array![0.6, 0.8];
        let error = response_sphere_log_map(ndarray::array![[-0.6, -0.8]].view(), base.view())
            .expect_err("every direction leads to the opposite point");
        assert!(error.contains("antipodal"), "{error}");
    }

    /// The mean of one point is that point, whatever stands opposite with weight zero.
    #[test]
    fn a_point_of_weight_zero_does_not_move_the_mean() {
        let values = array![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
        let weights = array![2.0_f64, 0.0];
        let mean = sphere_frechet_mean(values.view(), Some(weights.view())).expect("one point");
        for (axis, expected) in [1.0, 0.0, 0.0].into_iter().enumerate() {
            assert!((mean[axis] - expected).abs() < 1e-14, "expected e1, got {mean:?}");
        }
    }

    #[test]
    fn a_mean_of_no_weight_is_refused() {
        let values = array![[1.0, 0.0, 0.0]];
        let zero = array![0.0_f64];
        assert!(sphere_frechet_mean(values.view(), Some(zero.view())).is_err());
    }

    /// A vector normalized in f64 passes, one normalized in f32 or to six digits is refused with
    /// its defect, the band and the fix, and 10000 exponential steps stay inside the band.
    #[test]
    fn unit_entry_rule_accepts_f64_normalizations_and_refuses_the_rest() {
        let m = SphereManifold::new(2);
        let raw = array![0.3, -1.7, 2.9];
        let normalized = &raw / norm(raw.view());
        let tangent = array![0.0, 1.0, 0.0];
        assert!(m.log_map(normalized.view(), normalized.view()).is_ok());

        let band = gam_math::roundoff::unit_normalization_band(3);
        // A 1e-5 relative rescale, the size of a 6-digit or f32 normalization.
        let coarse = &normalized * (1.0 + 1.0e-5);
        match m.log_map(normalized.view(), coarse.view()) {
            Err(GeometryError::PointOffUnitSphere {
                squared_norm_defect,
                band: reported,
                ..
            }) => {
                assert!(squared_norm_defect > band);
                assert_eq!(reported, band);
                let message = GeometryError::PointOffUnitSphere {
                    context: "sphere operation",
                    squared_norm_defect,
                    band,
                }
                .to_string();
                assert!(message.contains("p / ‖p‖"), "{message}");
            }
            other => panic!("expected the coarse point to be refused, got {other:?}"),
        }

        let mut point = array![1.0, 0.0, 0.0];
        let step = array![0.0, 0.37, -0.21];
        for _ in 0..10_000 {
            point = m.exp_map(point.view(), step.view()).expect("exp step");
        }
        let squared_norm_defect = (dot(point.view(), point.view()) - 1.0).abs();
        assert!(
            squared_norm_defect <= band,
            "after 10000 exponential steps |‖p‖² − 1| = {squared_norm_defect:.3e} > {band:.3e}"
        );
        assert!(m.log_map(point.view(), point.view()).is_ok());
        assert!(m.project_tangent(point.view(), tangent.view()).is_ok());
    }
}
