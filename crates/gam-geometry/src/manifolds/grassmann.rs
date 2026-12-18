use ndarray::{Array1, Array2, ArrayView1};

use crate::manifold::{
    GeometryError, GeometryResult, RiemannianManifold, check_len, dot, flatten, from_flat,
    identity, inverse, projected_standard_basis_tangent, spectral_pullback,
    spectral_reconstruct, sym, symmetric_eigen,
};
use crate::manifolds::sphere::SphereManifold;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrassmannManifold {
    k: usize,
    n: usize,
}

impl GrassmannManifold {
    /// The Grassmannian `Gr(k, n)` of `k`-dimensional subspaces of `ℝⁿ`. It exists only for
    /// `1 ≤ k ≤ n`; any other pair is refused here, or `n − k` would underflow.
    pub fn new(k: usize, n: usize) -> GeometryResult<Self> {
        if k == 0 || n == 0 || k > n {
            return Err(GeometryError::InvalidPoint(
                "Grassmann Gr(k, n) requires 1 <= k <= n",
            ));
        }
        Ok(Self { k, n })
    }

    /// `Gr(1, n)` is the real projective space `ℝP^{n-1}`, whose double cover is the unit sphere
    /// `S^{n-1}` in the same flat coordinates. Within the injectivity radius `π/2` the two share
    /// geodesics, exponential and logarithm, so the sphere's formulas serve for `k == 1`. At a
    /// right angle the `(YᵀZ)⁻¹` of the general logarithm is singular; `log_map` treats that case
    /// by itself.
    fn as_sphere(&self) -> Option<SphereManifold> {
        (self.k == 1).then(|| SphereManifold::new(self.n - 1))
    }
}

impl RiemannianManifold for GrassmannManifold {
    fn dim(&self) -> usize {
        self.k * (self.n - self.k)
    }

    fn ambient_dim(&self) -> usize {
        self.n * self.k
    }

    fn tangent_basis(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        from_flat(point, self.n, self.k)?;
        projected_standard_basis_tangent(self, point, self.n, self.k)
    }

    fn exp_map(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        if let Some(sphere) = self.as_sphere() {
            return sphere.exp_map(point, tangent_vec);
        }
        // For the horizontal tangent Δ = (I−YYᵀ)Z and A = ΔᵀΔ the compact-SVD geodesic
        //
        //   Y V cos(Σ) Vᵀ + U sin(Σ) Vᵀ   is   Y cos(√A) + Δ sinc(√A).
        //
        // The second form has no singular vectors to differentiate and is analytic at repeated and
        // zero principal angles. Its result is orthonormal in exact arithmetic. A QR of it would be
        // a different map, whose backward would have to differentiate the QR convention too.
        use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
        let y = from_flat(point, self.n, self.k)?;
        let raw = from_flat(tangent_vec, self.n, self.k)?;
        let delta = &raw - &fast_ab(&y, &fast_atb(&y, &raw));
        let (_, _, cos_sqrt, sinc_sqrt) = grassmann_exp_factors(&delta)?;
        Ok(flatten(
            &(&fast_ab(&y, &cos_sqrt) + &fast_ab(&delta, &sinc_sqrt)),
        ))
    }

    fn log_map(
        &self,
        p_from: ArrayView1<'_, f64>,
        p_to: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        if let Some(sphere) = self.as_sphere() {
            // ±p_to span the same line, so the sphere's logarithm takes the one in p_from's
            // hemisphere; otherwise two lines ε apart would be π−ε apart. Orthogonal lines are the
            // cut locus, at distance π/2 with more than one shortest geodesic. The one along the
            // direction of p_to is the logarithm here, because a Fréchet mean exists also where two
            // responses happen to be orthogonal lines.
            check_len("Grassmann log_map base", p_from.len(), self.n)?;
            check_len("Grassmann log_map target", p_to.len(), self.n)?;
            let c = dot(p_from, p_to);
            let n = p_from.len();
            let scale = (dot(p_from, p_from) * dot(p_to, p_to)).sqrt();
            // The cosine is one `n`-term inner product, so it rounds by at most
            // `γ_n·‖p_from‖‖p_to‖`; a cosine inside that band is the cut locus.
            if c.abs() <= gam_linalg::roundoff::accumulation_growth(n) * scale {
                let mut dir = p_to.to_owned();
                dir.scaled_add(-c, &p_from);
                let norm = dir.dot(&dir).sqrt();
                // `n` products, `n` subtractions and the `n`-term norm.
                if norm <= gam_linalg::roundoff::accumulation_growth(3 * n) * scale {
                    return Ok(Array1::<f64>::zeros(p_from.len()));
                }
                dir.mapv_inplace(|x| x * (std::f64::consts::FRAC_PI_2 / norm));
                return Ok(dir);
            }
            if c < 0.0 {
                let aligned = -&p_to.to_owned();
                return sphere.log_map(p_from, aligned.view());
            }
            return sphere.log_map(p_from, p_to);
        }
        use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
        let y = from_flat(p_from, self.n, self.k)?;
        let z = from_flat(p_to, self.n, self.k)?;
        // The normal Z − Y(YᵀZ), and M = normal·(YᵀZ)⁻¹.
        let yt_z = fast_atb(&y, &z);
        let inv = inverse(&yt_z)?;
        let normal = z - fast_ab(&y, &yt_z);
        let m = fast_ab(&normal, &inv);
        let gram = fast_atb(&m, &m);
        let (_, v) = symmetric_eigen(&gram)?;
        let mut sigma = Array1::<f64>::zeros(self.k);
        // U = M·V, scaled column-wise by 1/tan(σ_j).
        let m_v = fast_ab(&m, &v);
        let mut u = Array2::<f64>::zeros((self.n, self.k));
        for j in 0..self.k {
            // tan σ_j = ‖M·v_j‖, read off M itself. The Gram eigenvalue tan²σ_j carries
            // the eigensolver's absolute band ε·tan²σ_max, which swamps a small angle
            // beside one near π/2; ‖M·v_j‖ carries only M's own rounding.
            let tan_sigma = m_v.column(j).dot(&m_v.column(j)).sqrt();
            sigma[j] = tan_sigma.atan();
            // `U·Σ` returns `M·v_j·atan(t)/t`, which is `M·v_j` shrunk by at most
            // one, so any positive `t` divides without amplifying anything; only
            // an exactly zero column has no direction.
            if tan_sigma > 0.0 {
                let inv_tan = 1.0 / tan_sigma;
                for i in 0..self.n {
                    u[[i, j]] = m_v[[i, j]] * inv_tan;
                }
            }
        }
        let mut diag = Array2::<f64>::zeros((self.k, self.k));
        for i in 0..self.k {
            diag[[i, i]] = sigma[i];
        }
        // Δ = U·Σ·Vᵀ.
        Ok(flatten(&gam_linalg::faer_ndarray::fast_abt(
            &fast_ab(&u, &diag),
            &v,
        )))
    }

    fn metric_tensor(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        check_len("Grassmann metric point", point.len(), self.ambient_dim())?;
        Ok(identity(self.ambient_dim()))
    }

    /// The metric is the embedded Frobenius one: `G·v = v`.
    fn metric_product(
        &self,
        point: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("Grassmann metric point", point.len(), self.ambient_dim())?;
        check_len("Grassmann metric tangent", tangent.len(), self.ambient_dim())?;
        Ok(tangent.to_owned())
    }

    fn project_tangent(
        &self,
        point: ArrayView1<'_, f64>,
        vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
        let y = from_flat(point, self.n, self.k)?;
        let z = from_flat(vec, self.n, self.k)?;
        // Z − Y(YᵀZ).
        let projected = &z - &fast_ab(&y, &fast_atb(&y, &z));
        Ok(flatten(&projected))
    }

    fn exp_map_vjp(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
        grad_output: ArrayView1<'_, f64>,
    ) -> GeometryResult<(Array1<f64>, Array1<f64>)> {
        if let Some(sphere) = self.as_sphere() {
            return sphere.exp_map_vjp(point, tangent_vec, grad_output);
        }
        let m = self.ambient_dim();
        check_len("Grassmann exp_map_vjp point", point.len(), m)?;
        check_len("Grassmann exp_map_vjp tangent", tangent_vec.len(), m)?;
        check_len("Grassmann exp_map_vjp grad", grad_output.len(), m)?;
        use gam_linalg::faer_ndarray::{fast_ab, fast_abt, fast_atb};

        // The forward factors, as in `exp_map`.
        let y = from_flat(point, self.n, self.k)?;
        let z = from_flat(tangent_vec, self.n, self.k)?;
        let g = from_flat(grad_output, self.n, self.k)?;
        let yt_z = fast_atb(&y, &z);
        let delta = &z - &fast_ab(&y, &yt_z);
        let (evals, vecs, cos_sqrt, sinc_sqrt) = grassmann_exp_factors(&delta)?;

        // Direct product terms of R = Y C + Δ S.
        let mut y_bar = fast_ab(&g, &cos_sqrt);
        let c_bar = fast_atb(&y, &g);
        let s_bar = fast_atb(&delta, &g);

        // C=cos(√A), S=sinc(√A). The Fréchet derivatives of functions of a symmetric A are
        // self-adjoint. Their divided differences are analytic at repeated and zero angles, so the
        // pullback does not depend on the eigenbasis of a clustered eigenspace.
        let a_bar =
            &spectral_pullback(&vecs, &evals, cos_sqrt_divided_difference, &sym(&c_bar))
                + &spectral_pullback(
                    &vecs,
                    &evals,
                    sinc_sqrt_divided_difference,
                    &sym(&s_bar),
                );

        // A=ΔᵀΔ contributes 2Δ·sym(Ā); the direct Δ pullback is G·S.
        let delta_bar = &fast_ab(&g, &sinc_sqrt) + &(2.0 * fast_ab(&delta, &sym(&a_bar)));

        // Adjoint of Δ = Z − Y(YᵀZ):
        //   Z̄ = B − Y(YᵀB)
        //   Ȳ += −B(YᵀZ)ᵀ − Z(BᵀY).
        let z_bar = &delta_bar - &fast_ab(&y, &fast_atb(&y, &delta_bar));
        y_bar = y_bar - &fast_abt(&delta_bar, &yt_z) - &fast_ab(&z, &fast_atb(&delta_bar, &y));

        Ok((flatten(&y_bar), flatten(&z_bar)))
    }
}

/// Eigensystem of `A=ΔᵀΔ` with `cos(√A)` and `sinc(√A)`. Negative round-off in the eigenvalues of
/// the Gram matrix is clamped to zero.
fn grassmann_exp_factors(
    delta: &Array2<f64>,
) -> GeometryResult<(Array1<f64>, Array2<f64>, Array2<f64>, Array2<f64>)> {
    use gam_linalg::faer_ndarray::fast_atb;
    let gram = sym(&fast_atb(delta, delta));
    let (mut evals, vecs) = symmetric_eigen(&gram)?;
    evals.mapv_inplace(|value| value.max(0.0));
    let cos_sqrt = spectral_reconstruct(&vecs, &evals.mapv(|lambda| lambda.sqrt().cos()));
    let sinc_sqrt = spectral_reconstruct(&vecs, &evals.mapv(|lambda| sinc(lambda.sqrt())));
    Ok((evals, vecs, cos_sqrt, sinc_sqrt))
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}

/// Divided difference of `c(λ)=cos(√λ)`, free of subtraction and right at repeated and zero angles:
/// `c[a,b] = −½ sinc((x+y)/2) sinc((x−y)/2)` with `x=√a`, `y=√b`.
fn cos_sqrt_divided_difference(a: f64, b: f64) -> f64 {
    let (x, y) = (a.sqrt(), b.sqrt());
    -0.5 * sinc(0.5 * (x + y)) * sinc(0.5 * (x - y))
}

/// Divided difference of `s(λ)=sinc(√λ)`. Near zero it is the power series
///
/// `s[a,b] = Σ_{m≥1} (−1)^m h_{m−1}(a,b)/(2m+1)!`,
///
/// summed until a term no longer changes the result. Away from zero a trigonometric identity in
/// `(u,v)=((√a+√b)/2,(√a−√b)/2)` avoids subtracting values at clustered angles. Both contain the
/// derivative at a repeated eigenvalue.
fn sinc_sqrt_divided_difference(a: f64, b: f64) -> f64 {
    if a.max(b) <= 1.0 {
        let mut m = 1_usize;
        let mut homogeneous = 1.0_f64; // h_0(a,b)
        let mut b_power = 1.0_f64;
        let mut factorial = 6.0_f64; // 3!
        let mut sign = -1.0_f64;
        let mut sum = sign * homogeneous / factorial;
        loop {
            b_power *= b;
            homogeneous = a * homogeneous + b_power;
            factorial *= ((2 * m + 2) * (2 * m + 3)) as f64;
            sign = -sign;
            m += 1;
            let next = sum + sign * homogeneous / factorial;
            if next == sum {
                return sum;
            }
            sum = next;
        }
    }

    // With one angle at zero and the other not small, the plain quotient is well conditioned (its
    // denominator is the large eigenvalue), while the u,v expression would be near 0/0.
    if a.min(b) <= f64::EPSILON * a.max(b) {
        return (sinc(a.sqrt()) - sinc(b.sqrt())) / (a - b);
    }
    let (x, y) = (a.sqrt(), b.sqrt());
    let u = 0.5 * (x + y);
    let v = 0.5 * (x - y);
    (u.cos() * sinc(v) - sinc(u) * v.cos()) / (2.0 * x * y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2};

    /// Two frames with the principal angles `angles`: column `j` of the identity frame turns in
    /// the plane of the axes `j` and `k + j`.
    fn frames_with_angles(n: usize, angles: &[f64]) -> (Array1<f64>, Array1<f64>) {
        let k = angles.len();
        assert!(n >= 2 * k, "disjoint rotation planes need n >= 2k");
        let mut y = Array2::<f64>::zeros((n, k));
        let mut z = Array2::<f64>::zeros((n, k));
        for (j, &theta) in angles.iter().enumerate() {
            y[[j, j]] = 1.0;
            z[[j, j]] = theta.cos();
            z[[k + j, j]] = theta.sin();
        }
        (flatten(&y), flatten(&z))
    }

    /// The distance is `√(Σ θ_j²)`, up to a hair below the cut locus at `π/2`, where `(YᵀZ)⁻¹`
    /// is worst, and with a repeated angle.
    #[test]
    fn geodesic_distance_equals_analytic_principal_angle_arc_length() {
        let gr = GrassmannManifold::new(2, 6).expect("Gr(2,6)");
        for angles in [[0.1_f64, 0.7], [0.9, 1.4], [0.3, 1.5705], [1.2, 1.2]] {
            let (y, z) = frames_with_angles(6, &angles);
            let log = gr.log_map(y.view(), z.view()).expect("log");
            let length = log.dot(&log).sqrt();
            let exact = angles.iter().map(|t| t * t).sum::<f64>().sqrt();
            assert!((length - exact).abs() < 1e-12, "{angles:?}: {length} is not {exact}");
        }
    }

    /// `log(exp(v)) = v` to a few ulps, from tiny angles to near the cut locus.
    #[test]
    fn exp_log_roundtrip_recovers_tangent_to_machine_precision() {
        let gr = GrassmannManifold::new(3, 9).expect("Gr(3,9)");
        for scale in [1e-7, 1e-4, 0.3, 1.0, 1.5] {
            let angles = [0.4 * scale, 0.7 * scale, scale];
            let (y, _) = frames_with_angles(9, &angles);
            let mut tangent = Array2::<f64>::zeros((9, 3));
            for (j, &theta) in angles.iter().enumerate() {
                tangent[[3 + j, j]] = theta;
            }
            let v = flatten(&tangent);
            let endpoint = gr.exp_map(y.view(), v.view()).expect("exp");
            let back = gr.log_map(y.view(), endpoint.view()).expect("log");
            let bound = 1e-13 * v.dot(&v).sqrt().max(1.0);
            for (got, want) in back.iter().zip(v.iter()) {
                assert!((got - want).abs() < bound, "scale {scale:e}: {got} is not {want}");
            }
        }
    }

    /// Orthogonal lines are the cut locus, at the distance `π/2`; the logarithm leads to the line.
    #[test]
    fn orthogonal_lines_have_a_logarithm_of_length_half_pi() {
        let lines = GrassmannManifold::new(1, 3).expect("Gr(1,3)");
        let (from, to) = (Array1::from(vec![1.0, 0.0, 0.0]), Array1::from(vec![0.0, 0.6, 0.8]));
        let log = lines.log_map(from.view(), to.view()).expect("log");
        assert!((log.dot(&log).sqrt() - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
        let back = lines.exp_map(from.view(), log.view()).expect("exp");
        assert!((back.dot(&to).abs() - 1.0).abs() < 1e-14, "{back} is another line than {to}");
    }

    #[test]
    fn a_line_in_another_space_is_refused() {
        let lines = GrassmannManifold::new(1, 3).expect("Gr(1,3)");
        let (three, two) = (Array1::from(vec![1.0, 0.0, 0.0]), Array1::from(vec![0.6, 0.8]));
        for (from, to) in [(&three, &two), (&two, &three), (&two, &two)] {
            let refused = lines.log_map(from.view(), to.view());
            assert!(matches!(refused, Err(GeometryError::DimensionMismatch { .. })), "{refused:?}");
        }
    }

    #[test]
    fn constructor_rejects_invalid_args() {
        assert!(GrassmannManifold::new(3, 2).is_err());
        assert!(GrassmannManifold::new(0, 3).is_err());
        assert!(GrassmannManifold::new(1, 0).is_err());
    }

    /// Repeated, nearly repeated and zero principal angles, where the divided differences of the
    /// two matrix functions take their limits; conformance_tests.rs has the generic tangents.
    #[test]
    fn exp_map_vjp_matches_differences_at_repeated_and_zero_angles() {
        let gr = GrassmannManifold::new(2, 6).unwrap();
        let (y, _) = frames_with_angles(6, &[0.0, 0.0]);
        let g = Array1::from(vec![
            0.7, -0.2, 0.1, 0.8, -0.5, 0.4, 0.9, -0.3, 0.2, 0.6, -0.8, 0.5,
        ]);
        let loss = |point: &Array1<f64>, tangent: &Array1<f64>| {
            gr.exp_map(point.view(), tangent.view()).expect("exp").dot(&g)
        };
        let eps = 1.0e-6;
        for (first, second) in [(0.7, 0.7), (0.9, 0.0), (1.2, 1.2 * (1.0 + 1.0e-10)), (0.0, 0.0)] {
            let mut tangent = Array2::<f64>::zeros((6, 2));
            tangent[[2, 0]] = first;
            tangent[[3, 1]] = second;
            let z = flatten(&tangent);
            let (grad_y, grad_z) = gr
                .exp_map_vjp(y.view(), z.view(), g.view())
                .expect("exp_map_vjp");
            for idx in 0..12 {
                let mut step = Array1::<f64>::zeros(12);
                step[idx] = eps;
                let y_slope = (loss(&(&y + &step), &z) - loss(&(&y - &step), &z)) / (2.0 * eps);
                let z_slope = (loss(&y, &(&z + &step)) - loss(&y, &(&z - &step))) / (2.0 * eps);
                for (analytic, slope) in [(grad_y[idx], y_slope), (grad_z[idx], z_slope)] {
                    assert!(
                        (analytic - slope).abs() <= 2.0e-5 * (1.0 + slope.abs()),
                        "angles {first} and {second}, entry {idx}: {analytic} and {slope}"
                    );
                }
            }
        }
    }
}
