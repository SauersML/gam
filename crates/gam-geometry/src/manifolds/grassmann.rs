use ndarray::{Array1, Array2, ArrayView1};

use crate::manifold::{
    GeometryError, GeometryResult, RiemannianManifold, check_len, dot, flatten, from_flat,
    identity, inverse, symmetric_eigen, projected_standard_basis_tangent, qr_thin, sym,
};
use crate::manifolds::sphere::SphereManifold;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrassmannManifold {
    k: usize,
    n: usize,
}

impl GrassmannManifold {
    /// Construct the Grassmannian `Gr(k, n)`, the set of `k`-dimensional
    /// subspaces of `ℝⁿ`. This object exists only for `1 ≤ k ≤ n`: with
    /// `k > n` there is no `k`-dimensional subspace of `ℝⁿ`, the dimension
    /// `k(n − k)` would be negative (and `n − k` underflows in `usize`), and
    /// the QR orthonormalization cannot produce a rank-`k` basis. The domain is
    /// rejected here, before any dimension, projection, exponential, or
    /// curvature computation can run on a nonexistent manifold.
    pub fn new(k: usize, n: usize) -> GeometryResult<Self> {
        if k == 0 || n == 0 || k > n {
            return Err(GeometryError::InvalidPoint(
                "Grassmann Gr(k, n) requires 1 <= k <= n",
            ));
        }
        Ok(Self { k, n })
    }

    fn orthonormalize(&self, y: &Array2<f64>) -> Array2<f64> {
        let (q, _) = qr_thin(y);
        q
    }

    /// For `k == 1` the Grassmannian `Gr(1, n)` is real projective space
    /// `ℝP^{n-1}`, whose orientation double cover is the unit sphere
    /// `S^{n-1}` (a single unit column is a point of the sphere, and the flat
    /// ambient coordinates coincide). Within the injectivity radius `π/2` the
    /// two share the same geodesics, exponential, logarithm, parallel
    /// transport, and (constant `+1`) sectional curvature, so we reuse the
    /// [`SphereManifold`] formulas — exactly as `St(n, 1)` does in
    /// [`StiefelManifold`](crate::manifolds::stiefel::StiefelManifold). This is
    /// essential at the principal-angle-`π/2` cut-locus boundary, where the
    /// `(YᵀZ)⁻¹` form used by the general-`k` `log_map` is singular but the
    /// sphere logarithm (denominator `1 + Y·Z`) is well defined, so e.g.
    /// transporting `e₂` from `e₁` to `e₂` correctly yields `-e₁` instead of
    /// failing.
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
        // Caller-side shape validation (see `projected_standard_basis_tangent`,
        // which documents that each caller keeps its own input validation).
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
        // For the horizontal tangent Δ = (I−YYᵀ)Z and A = ΔᵀΔ, the
        // usual compact-SVD geodesic
        //
        //   Y V cos(Σ) Vᵀ + U sin(Σ) Vᵀ
        //
        // is equivalently the gauge-free primary-matrix-function form
        //
        //   Y cos(√A) + Δ sinc(√A).
        //
        // This avoids differentiating singular vectors, remains analytic at
        // repeated/zero principal angles, and costs only the same k×k Gram
        // eigendecomposition as the prior SVD implementation. Since the two
        // terms are exactly orthonormal in exact arithmetic, no QR gauge change
        // is applied to the result; that would be a different map whose
        // backward would also have to differentiate the QR convention.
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
            // Gr(1,n) = ℝP^{n-1}: the line span(p_to) is represented equally by
            // ±p_to, so before applying the sphere logarithm we pick the
            // representative in p_from's hemisphere (p_from·q ≥ 0). Without this
            // the sphere would report distance π−ε for two nearly-identical
            // lines that are ε apart. At the projective cut locus p_from·p_to=0
            // (principal angle π/2) the log is not unique, so we reject it —
            // mirroring the (YᵀZ)⁻¹ singularity of the general-k branch below.
            // At the projective cut locus p_from·p_to = 0 (principal angle
            // pi/2) the minimal geodesic is non-unique, but the cut-locus
            // distance is exactly pi/2 and at least one minimal geodesic always
            // exists: it leaves p_from along the unit direction in span(p_to)
            // orthogonal to p_from. Rather than abort — which strands an
            // otherwise well-defined Frechet mean whenever two responses happen
            // to be orthogonal lines — return that canonical length-pi/2
            // tangent. It is a genuine Riemannian log (correct magnitude,
            // tangent at p_from), so exp∘log round-trips and the Karcher descent
            // converges; only the arbitrary choice among equivalent minimizers
            // is fixed.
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
        // YᵀZ (k×n · n×k), the normal Z − Y(YᵀZ) and M = normal·(YᵀZ)⁻¹ (n×k · k×k),
        // and MᵀM (k×n · n×k): all carry n, GPU-dispatched via fast_atb/fast_ab.
        let yt_z = fast_atb(&y, &z);
        let inv = inverse(&yt_z)?;
        let normal = z - fast_ab(&y, &yt_z);
        let m = fast_ab(&normal, &inv);
        let gram = fast_atb(&m, &m);
        let (_, v) = symmetric_eigen(&gram)?;
        let mut sigma = Array1::<f64>::zeros(self.k);
        // U = M·V scaled column-wise by 1/tan(σ_j) (M·V is n×k · k×k, carrying n).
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
        // Δ = U·Σ·Vᵀ: n×k · k×k · k×k, GPU-dispatched.
        Ok(flatten(&gam_linalg::faer_ndarray::fast_abt(
            &fast_ab(&u, &diag),
            &v,
        )))
    }

    fn metric_tensor(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        check_len("Grassmann metric point", point.len(), self.ambient_dim())?;
        Ok(identity(self.ambient_dim()))
    }

    /// The canonical metric is the embedded Frobenius one, so `G·v = v`: `O(nk)`
    /// where the dense tensor holds `(nk)²` doubles.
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
        // Z − Y(YᵀZ): YᵀZ (k×n · n×k) and Y·(YᵀZ) (n×k · k×k) both carry n,
        // GPU-dispatched via fast_atb/fast_ab.
        let projected = &z - &fast_ab(&y, &fast_atb(&y, &z));
        Ok(flatten(&projected))
    }

    /// The Grassmannian carries the canonical metric `⟨Δ₁,Δ₂⟩ = tr(Δ₁ᵀΔ₂)`,
    /// which is the *embedded* Frobenius inner product restricted to the
    /// horizontal tangent space. The Riemannian gradient is therefore the
    /// horizontal (Frobenius-orthogonal) projection of the ambient gradient —
    /// exactly [`Self::project_tangent`] — not the dense metric-raising default.
    fn riemannian_gradient(
        &self,
        point: ArrayView1<'_, f64>,
        euclidean_grad: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.project_tangent(point, euclidean_grad)
    }

    /// QR retraction `R_Y(Δ) = qf(Y + Δ)`. This is a first-order retraction,
    /// distinct from the Riemannian [`exp_map`](Self::exp_map); the two agree
    /// only to first order in `Δ`.
    fn retract(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        let y = from_flat(point, self.n, self.k)?;
        let tangent = from_flat(
            self.project_tangent(point, tangent_vec)?.view(),
            self.n,
            self.k,
        )?;
        Ok(flatten(&self.orthonormalize(&(y + tangent))))
    }

    /// The QR retraction `qf(Y + Δ)` is only a FIRST-ORDER retraction, so
    /// `D²(f∘R_Y)(0) ≠ Hess f(Y)` in general. The trust region must therefore
    /// not score the Riemannian-Hessian quadratic term against this retraction;
    /// it falls back to the first-order-correct Cauchy model (issue #956).
    fn retraction_is_second_order(&self) -> bool {
        false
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

        // Recompute the exact gauge-free forward factorization used by
        // `exp_map`: Δ=(I−YYᵀ)Z, A=ΔᵀΔ,
        // R=Y cos(√A)+Δ sinc(√A).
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

        // C=cos(√A), S=sinc(√A). Primary functions of symmetric A have
        // self-adjoint Fréchet derivatives under the Frobenius pairing. Their
        // divided differences below are analytic at repeated and zero angles,
        // so the pullback is invariant to the arbitrary eigenbasis of a
        // clustered eigenspace.
        let a_bar =
            &symmetric_primary_pullback(&vecs, &evals, cos_sqrt_divided_difference, &sym(&c_bar))
                + &symmetric_primary_pullback(
                    &vecs,
                    &evals,
                    sinc_sqrt_divided_difference,
                    &sym(&s_bar),
                );

        // A=ΔᵀΔ contributes 2Δ·sym(Ā); S is symmetric, so the
        // direct Δ pullback is G·S.
        let delta_bar = &fast_ab(&g, &sinc_sqrt) + &(2.0 * fast_ab(&delta, &sym(&a_bar)));

        // Adjoint of Δ = Z − Y(YᵀZ):
        //   Z̄ = B − Y(YᵀB)
        //   Ȳ += −B(YᵀZ)ᵀ − Z(BᵀY).
        let z_bar = &delta_bar - &fast_ab(&y, &fast_atb(&y, &delta_bar));
        y_bar = y_bar - &fast_abt(&delta_bar, &yt_z) - &fast_ab(&z, &fast_atb(&delta_bar, &y));

        Ok((flatten(&y_bar), flatten(&z_bar)))
    }
}

/// Spectral factors for the gauge-free Grassmann exponential
/// `Y cos(√A) + Δ sinc(√A)`, `A=ΔᵀΔ`. Eigenvalues of a Gram
/// matrix are non-negative analytically; tiny negative round-off is clamped in
/// exactly the same way as [`thin_svd_gram`].
fn grassmann_exp_factors(
    delta: &Array2<f64>,
) -> GeometryResult<(Array1<f64>, Array2<f64>, Array2<f64>, Array2<f64>)> {
    use gam_linalg::faer_ndarray::fast_atb;
    let gram = sym(&fast_atb(delta, delta));
    let (mut evals, vecs) = symmetric_eigen(&gram)?;
    evals.mapv_inplace(|value| value.max(0.0));
    let cos_sqrt = symmetric_primary_reconstruct(&vecs, &evals, |lambda| lambda.sqrt().cos());
    let sinc_sqrt = symmetric_primary_reconstruct(&vecs, &evals, |lambda| sinc(lambda.sqrt()));
    Ok((evals, vecs, cos_sqrt, sinc_sqrt))
}

fn symmetric_primary_reconstruct(
    vecs: &Array2<f64>,
    evals: &Array1<f64>,
    f: impl Fn(f64) -> f64,
) -> Array2<f64> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_abt};
    let n = evals.len();
    let mut diag = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        diag[[i, i]] = f(evals[i]);
    }
    fast_abt(&fast_ab(vecs, &diag), vecs)
}

/// Apply the adjoint of a symmetric primary matrix function's Fréchet
/// derivative. The Daleckii–Krein multiplier is symmetric, hence the derivative
/// is self-adjoint in the Frobenius pairing.
fn symmetric_primary_pullback(
    vecs: &Array2<f64>,
    evals: &Array1<f64>,
    divided_difference: impl Fn(f64, f64) -> f64,
    cotangent: &Array2<f64>,
) -> Array2<f64> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_abt, fast_atb};
    let mut inner = fast_ab(&fast_atb(vecs, cotangent), vecs);
    for i in 0..evals.len() {
        for j in 0..evals.len() {
            inner[[i, j]] *= divided_difference(evals[i], evals[j]);
        }
    }
    fast_abt(&fast_ab(vecs, &inner), vecs)
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}

/// Divided difference of `c(λ)=cos(√λ)`. With `x=√a`, `y=√b`,
/// the subtraction-free identity
/// `c[a,b] = −½ sinc((x+y)/2) sinc((x−y)/2)` includes the repeated and
/// zero-angle limits directly.
fn cos_sqrt_divided_difference(a: f64, b: f64) -> f64 {
    let (x, y) = (a.sqrt(), b.sqrt());
    -0.5 * sinc(0.5 * (x + y)) * sinc(0.5 * (x - y))
}

/// Divided difference of `s(λ)=sinc(√λ)`. Near zero, evaluate the
/// entire power series
///
/// `s[a,b] = Σ_{m≥1} (−1)^m h_{m−1}(a,b)/(2m+1)!`
///
/// until adding the next term cannot change the f64 result. Away from zero the
/// trigonometric identity in `(u,v)=((√a+√b)/2,(√a−√b)/2)` avoids
/// subtracting values at clustered angles. Both forms contain the repeated
/// eigenvalue derivative analytically; no eigen-gap cutoff or finite difference
/// is used.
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

    // If one angle is at machine zero while the other is not small, the direct
    // quotient is well conditioned (its denominator is the large eigenvalue)
    // and avoids a 0/0-shaped u,v expression.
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

    /// Row-major flatten of an `n×k` frame into the `vec[r*k + c] = M[r, c]`
    /// layout `from_flat`/`flatten` use.
    fn flat(m: &Array2<f64>) -> Array1<f64> {
        let (rows, cols) = m.dim();
        let mut v = Array1::<f64>::zeros(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                v[r * cols + c] = m[[r, c]];
            }
        }
        v
    }

    /// Build two orthonormal `n×k` frames whose principal angles are EXACTLY the
    /// supplied `angles`, by rotating column `j` of the identity frame inside the
    /// disjoint coordinate 2-plane `(e_j, e_{k+j})`. With the `k` rotation planes
    /// pairwise orthogonal, `Y = [e_0 … e_{k-1}]` and
    /// `Z = [cosθ_j e_j + sinθ_j e_{k+j}]_j` satisfy `YᵀZ = diag(cosθ_j)`, so the
    /// principal angles of `span(Y), span(Z)` are precisely `θ_j` — analytic
    /// ground truth, no SVD/`arccos` conditioning and no external tool. Requires
    /// `n ≥ 2k` so the rotation planes do not overlap.
    fn frames_with_angles(n: usize, k: usize, angles: &[f64]) -> (Array2<f64>, Array2<f64>) {
        assert!(n >= 2 * k, "disjoint rotation planes need n >= 2k");
        assert_eq!(angles.len(), k);
        let mut y = Array2::<f64>::zeros((n, k));
        let mut z = Array2::<f64>::zeros((n, k));
        for (j, &theta) in angles.iter().enumerate() {
            y[[j, j]] = 1.0;
            z[[j, j]] = theta.cos();
            z[[k + j, j]] = theta.sin();
        }
        (y, z)
    }

    #[test]
    fn geodesic_distance_equals_analytic_principal_angle_arc_length() {
        // Gr(2, 6): two subspaces with KNOWN principal angles spanning the whole
        // injectivity-radius range, including an angle essentially at the π/2 cut
        // (where the `(YᵀZ)⁻¹` form is most stressed). The geodesic distance must
        // equal sqrt(Σ θ_j²) — the exact arc-length — to f64 linear-algebra noise.
        let gr = GrassmannManifold::new(2, 6).expect("Gr(2,6)");
        let cases: [[f64; 2]; 4] = [
            [0.1, 0.7],
            [0.9, 1.4],
            [0.3, 1.5705], // one angle a hair below π/2 ≈ 1.5708
            [1.2, 1.2],    // degenerate (repeated) angle: V-block is an arbitrary rotation
        ];
        for angles in cases {
            let (y, z) = frames_with_angles(6, 2, &angles);
            let log = gr
                .log_map(flat(&y).view(), flat(&z).view())
                .expect("log_map between known-angle frames");
            let dist: f64 = log.iter().map(|x| x * x).sum::<f64>().sqrt();
            let analytic: f64 = angles.iter().map(|t| t * t).sum::<f64>().sqrt();
            assert!(
                (dist - analytic).abs() < 1e-12,
                "geodesic distance {dist:.16} != analytic arc-length {analytic:.16} for \
                 angles {angles:?}"
            );
        }
    }

    #[test]
    fn exp_log_roundtrip_recovers_tangent_to_machine_precision() {
        // exp_P(v) then log back must return v componentwise — at both tiny
        // (sub-microradian) and near-π/2 scales. (A claim that "the recovered
        // tangent's singular spectrum must equal the input principal angles"
        // used to sit here; it described code that is not below -- no SVD is
        // computed -- and it is redundant anyway: Δ is BUILT with singular
        // values exactly `angles`, so componentwise agreement to `tol` bounds
        // the spectrum difference by `tol` via Weyl, and the isometry assertion
        // pins ‖Σ‖₂ directly.) This pins gam's exp/log
        // involution against analytic truth (atan-recovered, well-conditioned),
        // independent of the arccos-near-1 endpoint extraction the e2e test uses.
        let gr = GrassmannManifold::new(3, 9).expect("Gr(3,9)");
        let scales: [f64; 5] = [1e-7, 1e-4, 0.3, 1.0, 1.5];
        let dirs: [[f64; 3]; 1] = [[0.4, 0.7, 1.0]]; // distinct so V is well separated
        for s in scales {
            for d in dirs {
                let angles = [d[0] * s, d[1] * s, d[2] * s];
                // Tangent matrix Δ = U Σ Vᵀ with U the rotation-plane image axes,
                // V = I, Σ = diag(angles): a horizontal tangent at Y whose compact
                // SVD spectrum is exactly `angles`.
                let (y, _z) = frames_with_angles(9, 3, &angles);
                let mut tangent = Array2::<f64>::zeros((9, 3));
                for (j, &theta) in angles.iter().enumerate() {
                    tangent[[3 + j, j]] = theta; // e_{k+j} direction, magnitude θ_j
                }
                let y_flat = flat(&y);
                let v_flat = flat(&tangent);
                // The tangent is horizontal (YᵀΔ = 0 by construction).
                let endpoint = gr
                    .exp_map(y_flat.view(), v_flat.view())
                    .expect("exp_map of horizontal tangent");
                let v_rec = gr
                    .log_map(y_flat.view(), endpoint.view())
                    .expect("log_map of geodesic endpoint");
                let mut max_abs = 0.0_f64;
                for (a, b) in v_rec.iter().zip(v_flat.iter()) {
                    max_abs = max_abs.max((a - b).abs());
                }
                let truth_norm: f64 = angles.iter().map(|t| t * t).sum::<f64>().sqrt();
                // Bound source: the ulp scale of the closed-form maps. exp on
                // Gr(k,n) is Y V cosΣ Vᵀ + U sinΣ Vᵀ and log is its atan
                // inverse -- no iteration -- so the achievable error is a few ε
                // times the larger of ‖v‖ and ‖Y‖ = 1, i.e. ~1e-15.
                // `1e-13 * max(‖v‖, 1)` is 100× that. The old `1e-10` was
                // ABSOLUTE while the `scales` sweep reaches s = 1e-7, where the
                // tangent components are ~4e-8: a 1e-3 RELATIVE error passed at
                // exactly the small-angle end this test's name
                // ("to_machine_precision") advertises.
                let tol = 1e-13 * truth_norm.max(1.0);
                assert!(
                    max_abs < tol,
                    "exp/log roundtrip error {max_abs:.3e} exceeds {tol:.3e} at scale {s:.1e} \
                     (angles {angles:?})"
                );
                // Isometry: ‖log(exp v)‖_F == ‖v‖_F == ‖angles‖₂. Same source.
                let rec_norm: f64 = v_rec.iter().map(|x| x * x).sum::<f64>().sqrt();
                assert!(
                    (rec_norm - truth_norm).abs() < tol,
                    "isometry error {:.3e} exceeds {tol:.3e} at scale {s:.1e}",
                    (rec_norm - truth_norm).abs()
                );
            }
        }
    }

    #[test]
    fn constructor_rejects_invalid_args() {
        assert!(GrassmannManifold::new(3, 2).is_err());
        assert!(GrassmannManifold::new(0, 3).is_err());
        assert!(GrassmannManifold::new(1, 0).is_err());
        assert!(GrassmannManifold::new(2, 2).is_ok());
        assert!(GrassmannManifold::new(1, 4).is_ok());
    }

    #[test]
    fn dim_and_ambient_dim_are_correct() {
        let gr = GrassmannManifold::new(2, 5).unwrap();
        assert_eq!(gr.dim(), 6);
        assert_eq!(gr.ambient_dim(), 10);
        let gr14 = GrassmannManifold::new(1, 4).unwrap();
        assert_eq!(gr14.dim(), 3);
        assert_eq!(gr14.ambient_dim(), 4);
    }

    #[test]
    fn project_tangent_is_horizontal() {
        let gr = GrassmannManifold::new(2, 4).unwrap();
        let y =
            flat(&Array2::from_shape_vec((4, 2), vec![1., 0., 0., 1., 0., 0., 0., 0.]).unwrap());
        let v =
            flat(&Array2::from_shape_vec((4, 2), vec![1., 1., 1., 1., 1., 0., 0., 1.]).unwrap());
        let h_flat = gr.project_tangent(y.view(), v.view()).unwrap();
        // Y = [e0, e1], so YᵀH[a, b] = H[a, b] (rows 0 and 1 of H in n×k layout).
        for a in 0..2usize {
            for b in 0..2usize {
                let yth_ab: f64 = (0..4)
                    .map(|r| {
                        let ya = if r == a { 1.0 } else { 0.0 };
                        ya * h_flat[r * 2 + b]
                    })
                    .sum();
                assert!(yth_ab.abs() < 1e-12, "YᵀH[{a},{b}] = {yth_ab}");
            }
        }
    }

    #[test]
    fn retract_stays_on_manifold() {
        let gr = GrassmannManifold::new(2, 4).unwrap();
        let y =
            flat(&Array2::from_shape_vec((4, 2), vec![1., 0., 0., 1., 0., 0., 0., 0.]).unwrap());
        let delta =
            flat(&Array2::from_shape_vec((4, 2), vec![0., 0., 0., 0., 0.3, 0.1, 0., 0.2]).unwrap());
        let q_flat = gr.retract(y.view(), delta.view()).unwrap();
        let n = 4usize;
        let k = 2usize;
        let mut qtq = [[0.0_f64; 2]; 2];
        for r in 0..n {
            for a in 0..k {
                for b in 0..k {
                    qtq[a][b] += q_flat[r * k + a] * q_flat[r * k + b];
                }
            }
        }
        for i in 0..k {
            for j in 0..k {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (qtq[i][j] - want).abs() < 1e-12,
                    "QᵀQ[{i},{j}] = {}",
                    qtq[i][j]
                );
            }
        }
    }

    #[test]
    fn metric_tensor_is_ambient_identity() {
        let gr = GrassmannManifold::new(2, 3).unwrap();
        let y = flat(&Array2::from_shape_vec((3, 2), vec![1., 0., 0., 1., 0., 0.]).unwrap());
        let g = gr.metric_tensor(y.view()).unwrap();
        let amb = gr.ambient_dim();
        assert_eq!(g.dim(), (amb, amb));
        for i in 0..amb {
            for j in 0..amb {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (g[[i, j]] - want).abs() < 1e-14,
                    "G[{i},{j}] = {}",
                    g[[i, j]]
                );
            }
        }
    }

    /// Test-only central-difference oracle for the exact ambient VJP. Point
    /// perturbations deliberately range over raw ambient coordinates: the
    /// public backward contract differentiates the concrete Rust map, including
    /// its horizontal projection, rather than silently projecting cotangents
    /// after the fact.
    fn assert_exp_vjp_matches_fd(y: &Array2<f64>, z: &Array2<f64>, g: &Array2<f64>) {
        let (n, k) = y.dim();
        let gr = GrassmannManifold::new(k, n).unwrap();
        let (yf, zf, gf) = (flat(y), flat(z), flat(g));
        let (grad_y, grad_z) = gr
            .exp_map_vjp(yf.view(), zf.view(), gf.view())
            .expect("analytic Grassmann VJP");
        let loss = |point: &Array1<f64>, tangent: &Array1<f64>| {
            gr.exp_map(point.view(), tangent.view())
                .expect("Grassmann exp")
                .dot(&gf)
        };
        let eps = 1.0e-6;
        for idx in 0..n * k {
            let mut direction = Array1::<f64>::zeros(n * k);
            direction[idx] = 1.0;
            let fd_y = (loss(&(&yf + &(&direction * eps)), &zf)
                - loss(&(&yf - &(&direction * eps)), &zf))
                / (2.0 * eps);
            let fd_z = (loss(&yf, &(&zf + &(&direction * eps)))
                - loss(&yf, &(&zf - &(&direction * eps))))
                / (2.0 * eps);
            let scale_y = 1.0 + fd_y.abs();
            let scale_z = 1.0 + fd_z.abs();
            assert!(
                (grad_y[idx] - fd_y).abs() <= 2.0e-5 * scale_y,
                "point VJP[{idx}]={} != FD {fd_y}",
                grad_y[idx]
            );
            assert!(
                (grad_z[idx] - fd_z).abs() <= 2.0e-5 * scale_z,
                "tangent VJP[{idx}]={} != FD {fd_z}",
                grad_z[idx]
            );
        }
    }

    #[test]
    fn exp_map_vjp_matches_fd_for_distinct_principal_angles() {
        let (y, _) = frames_with_angles(6, 2, &[0.0, 0.0]);
        let z = Array2::from_shape_vec(
            (6, 2),
            vec![
                0.2, -0.1, 0.05, 0.3, 0.7, -0.2, 0.1, 1.1, -0.4, 0.3, 0.2, 0.5,
            ],
        )
        .unwrap();
        let g = Array2::from_shape_vec(
            (6, 2),
            vec![
                0.3, -0.8, 0.6, 0.1, -0.2, 0.5, 0.9, -0.4, 0.7, 0.2, -0.1, 0.4,
            ],
        )
        .unwrap();
        assert_exp_vjp_matches_fd(&y, &z, &g);
    }

    #[test]
    fn exp_map_vjp_matches_fd_for_repeated_principal_angles() {
        let (y, _) = frames_with_angles(6, 2, &[0.0, 0.0]);
        let theta = 0.7;
        let mut z = Array2::<f64>::zeros((6, 2));
        // ΔᵀΔ = θ²I: the Gram eigenbasis is arbitrary, so this pins the
        // analytic repeated-eigenvalue limit rather than an SVD-vector gauge.
        z[[2, 0]] = theta;
        z[[3, 1]] = theta;
        let g = Array2::from_shape_vec(
            (6, 2),
            vec![
                0.5, 0.1, -0.3, 0.7, 0.8, -0.2, 0.4, 0.9, -0.6, 0.2, 0.3, -0.5,
            ],
        )
        .unwrap();
        assert_exp_vjp_matches_fd(&y, &z, &g);
    }

    #[test]
    fn exp_map_vjp_matches_fd_at_zero_principal_angle() {
        let (y, _) = frames_with_angles(6, 2, &[0.0, 0.0]);
        let mut z = Array2::<f64>::zeros((6, 2));
        z[[2, 0]] = 0.9;
        // Second singular value is exactly zero, exercising c'(0)=-1/2 and
        // s'(0)=-1/6 without an eigen-gap branch.
        let g = Array2::from_shape_vec(
            (6, 2),
            vec![
                0.2, -0.4, 0.8, 0.3, -0.7, 0.5, 0.1, 0.6, -0.2, 0.9, 0.4, -0.1,
            ],
        )
        .unwrap();
        assert_exp_vjp_matches_fd(&y, &z, &g);
    }

    #[test]
    fn principal_angle_divided_differences_use_exact_zero_limits() {
        assert_eq!(cos_sqrt_divided_difference(0.0, 0.0), -0.5);
        assert_eq!(sinc_sqrt_divided_difference(0.0, 0.0), -1.0 / 6.0);
    }

    #[test]
    fn exp_map_vjp_matches_fd_for_nearly_repeated_large_angles() {
        let (y, _) = frames_with_angles(6, 2, &[0.0, 0.0]);
        let mut z = Array2::<f64>::zeros((6, 2));
        let theta = 1.2;
        z[[2, 0]] = theta;
        z[[3, 1]] = theta * (1.0 + 1.0e-10);
        let g = Array2::from_shape_vec(
            (6, 2),
            vec![
                0.7, -0.2, 0.1, 0.8, -0.5, 0.4, 0.9, -0.3, 0.2, 0.6, -0.8, 0.5,
            ],
        )
        .unwrap();
        assert_exp_vjp_matches_fd(&y, &z, &g);
    }

    #[test]
    fn exp_map_vjp_zero_tangent_has_closed_form_pullback() {
        let gr = GrassmannManifold::new(2, 5).unwrap();
        let (y, _) = frames_with_angles(5, 2, &[0.0, 0.0]);
        let z = Array2::<f64>::zeros((5, 2));
        let g = Array2::from_shape_vec(
            (5, 2),
            vec![0.4, -0.2, 0.7, 0.3, -0.5, 0.9, 0.1, -0.6, 0.8, 0.2],
        )
        .unwrap();
        let (grad_y, grad_z) = gr
            .exp_map_vjp(flat(&y).view(), flat(&z).view(), flat(&g).view())
            .unwrap();
        let projected_g = gr
            .project_tangent(flat(&y).view(), flat(&g).view())
            .unwrap();
        for idx in 0..grad_y.len() {
            assert!((grad_y[idx] - flat(&g)[idx]).abs() <= 2.0 * f64::EPSILON);
            assert!((grad_z[idx] - projected_g[idx]).abs() <= 2.0 * f64::EPSILON);
        }
    }
}
