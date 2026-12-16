//! Exact tension and stiffness penalties of a Duchon smooth with a length scale.
//!
//! The smooth is `f(x) = Σ_i α_i φ(|x − c_i|)` plus a polynomial, where `φ` has the
//! spectrum `ρ^{−2m} (κ² + ρ²)^{−s}`. The penalty of order `q` is the integral of
//! `|∇f|²` (`q = 1`) or `(Δf)²` (`q = 2`) over `R^d`, so it is `αᵀGα` with
//! `G_ij = g(|c_i − c_j|)` and `g` has the spectrum `ρ^{2q−4m} (κ² + ρ²)^{−2s}`.
//!
//! The coefficients are orthogonal to the constant, so `g` may be replaced by
//! `g(r) − g(0)`. That difference keeps its digits for nearly coincident centers,
//! where `g` itself is almost constant.

use super::*;

/// `g(r) − g(0)` for one penalty order.
///
/// The identity `A^{−a} B^{−b} = ∫₀¹ t^{a−1}(1−t)^{b−1} (tA + (1−t)B)^{−a−b} dt / B(a, b)`
/// with `A = ρ²`, `B = κ² + ρ²`, `a = 2m`, `b = 2s` and `t = 1 − u²` makes `g` an
/// integral over `u` of Matérn kernels with inverse length `uκ`:
///
/// ```text
/// g(r) = C κ^{−2ν} ∫₀¹ (1 − u²)^{2m−1} u^{d+2q−4m−1} h(uκr) du,
/// ν = 2(m + s) − q − d/2,    C^{−1} = Γ(2m) Γ(2s) 2^{2(m+s)−2} (2π)^{d/2}.
/// ```
///
/// Applying `(−Δ)^q` to a Matérn kernel gives `h` in the shapes
/// `S_i(z) = z^{ν+i} K_{ν−i}(z)`:
///
/// ```text
/// h = Σ_{i≤q} (−1)^i C(q, i) ∏_{i≤k<q} (d + 2k) S_i.
/// ```
///
/// Only `S_0` differs from zero at `z = 0`. Since `z S_i′ = 2i S_i − S_{i+1}`, a
/// derivative in `ln κ` maps the coefficients `a_i` of the shapes to
/// `(2i − 2ν) a_i − a_{i−1}`.
pub(crate) struct DuchonPairKernel {
    q: usize,
    nu: f64,
    /// `S_0(0) = 2^{ν−1} Γ(ν)`.
    origin: f64,
    /// Factor of `z^{2ν}` in the expansion of `S_0` at zero.
    singular: f64,
    /// Coefficients of the shapes in the kernel and in its first two derivatives
    /// in `ln κ`.
    coefficients: [[f64; 5]; 3],
    /// `uκ` and the weight at each quadrature node.
    nodes: Vec<(f64, f64)>,
}

impl DuchonPairKernel {
    /// `None` where the closed form is not used. The integral over `R^d` needs
    /// `4(m + s) > d + 2q` (short distances) and `d + 2q > 4m` (long distances);
    /// `2m > q` is asked for as well.
    pub(crate) fn new(q: usize, d: usize, m: usize, s: usize, kappa: f64) -> Option<Self> {
        assert!(q == 1 || q == 2, "penalty order must be 1 or 2, got {q}");
        if !(4 * (m + s) > d + 2 * q && d + 2 * q > 4 * m && 2 * m > q) {
            return None;
        }
        let half_d = 0.5 * d as f64;
        let nu = (2 * (m + s) - q) as f64 - half_d;

        let mut coefficients = [[0.0; 5]; 3];
        let mut product = 1.0;
        for i in (0..=q).rev() {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let binomial = if q == 2 && i == 1 { 2.0 } else { 1.0 };
            coefficients[0][i] = sign * binomial * product;
            product *= d as f64 + 2.0 * i as f64 - 2.0;
        }
        for order in 0..2 {
            for i in 0..=q + order + 1 {
                let below = if i > 0 { coefficients[order][i - 1] } else { 0.0 };
                coefficients[order + 1][i] =
                    2.0 * (i as f64 - nu) * coefficients[order][i] - below;
            }
        }

        let scale = kappa.powf(-2.0 * nu)
            / (factorial_f64(2 * m - 1)
                * factorial_f64(2 * s - 1)
                * 2.0_f64.powi(2 * (m + s) as i32 - 1)
                * (2.0 * std::f64::consts::PI).powf(half_d));
        // Measured in 3, 5 and 7 dimensions, the rule is exact to rounding up to κr = 300.
        // Its relative error is at most 1e-6 at κr = 1,000 and 3e-4 from 3,000 to 100,000.
        let (points, weights) = gam_math::special::gauss_legendre(64);
        let nodes = points
            .iter()
            .zip(&weights)
            .map(|(point, weight)| {
                let u = 0.5 * (1.0 + point);
                let density = (1.0 - u * u).powi(2 * m as i32 - 1)
                    * u.powi((d + 2 * q - 4 * m) as i32 - 1);
                (u * kappa, scale * weight * density)
            })
            .collect();

        // S_0 = π(I_{−ν} − I_ν) z^ν / (2 sin νπ); at integer ν the limit has a logarithm.
        let sign = if nu.floor() % 2.0 == 0.0 { 1.0 } else { -1.0 };
        let factor = if nu.fract() == 0.0 {
            sign
        } else {
            -0.5 * std::f64::consts::PI * sign
        };
        Some(Self {
            q,
            nu,
            origin: 2.0_f64.powf(nu - 1.0) * gamma_lanczos(nu),
            singular: factor / (2.0_f64.powf(nu) * gamma_lanczos(nu + 1.0)),
            coefficients,
            nodes,
        })
    }

    /// `g(r) − g(0)` and its first `N − 1` derivatives in `ln κ`.
    pub(crate) fn jet<const N: usize>(&self, r: f64) -> [f64; N] {
        let mut jet = [0.0; N];
        if r > 0.0 {
            for &(kappa_u, weight) in &self.nodes {
                let shapes = self.shapes(kappa_u * r, self.q + N - 1);
                for (total, row) in jet.iter_mut().zip(&self.coefficients) {
                    let sum: f64 = row.iter().zip(&shapes).map(|(a, shape)| a * shape).sum();
                    *total += weight * sum;
                }
            }
        }
        jet
    }

    /// `S_i(z)` for `i ≤ top`, and `S_0(z) − S_0(0)` in slot 0.
    fn shapes(&self, z: f64, top: usize) -> [f64; 5] {
        // z^μ K_μ(z) for μ = half, half + 1, …: bounded, and stable upward.
        let half = self.nu.fract();
        let mut ladder: SmallVec<[f64; 32]> = if half == 0.0 {
            smallvec![bessel_k0_stable(z), z * bessel_k1_stable(z)]
        } else {
            let lowest = std::f64::consts::FRAC_PI_2.sqrt() * (-z).exp();
            smallvec![lowest, lowest * (1.0 + z)]
        };
        let largest = self.nu.max(top as f64 - self.nu);
        while half + ladder.len() as f64 <= largest {
            let last = ladder.len() - 1;
            let mu = half + last as f64;
            ladder.push(z * z * ladder[last - 1] + 2.0 * mu * ladder[last]);
        }
        let mut shapes = [0.0; 5];
        for (i, shape) in shapes.iter_mut().enumerate().take(top + 1) {
            let i = i as f64;
            let power = 2.0 * self.nu.min(i);
            *shape = z.powi(power as i32) * ladder[((self.nu - i).abs() - half) as usize];
        }
        shapes[0] = self.shape_above_origin(z, shapes[0]);
        shapes
    }

    /// `S_0(z) − S_0(0)` from `shape = S_0(z)`, without cancellation.
    ///
    /// While the shape is above half its value at zero, the difference is the
    /// ascending series without its constant term:
    ///
    /// ```text
    /// S_0(0) Σ_{k≥1} (−z²/4)^k / (k! (ν−1)⋯(ν−k))  +  singular · z^{2ν} Σ_{k≥0} b_k (z²/4)^k / (k! (ν+1)⋯(ν+k)).
    /// ```
    ///
    /// For half-integer `ν`, `b_k = 1`. For integer `ν` the first sum stops before
    /// `k = ν` and `b_k = (ψ(k+1) + ψ(ν+k+1))/2 − ln(z/2)`.
    fn shape_above_origin(&self, z: f64, shape: f64) -> f64 {
        if shape <= 0.5 * self.origin {
            return shape - self.origin;
        }
        let nu = self.nu;
        let integer = nu.fract() == 0.0;
        let quarter = 0.25 * z * z;
        let mut total = 0.0_f64;
        let mut term = self.origin;
        let mut k = 1.0;
        while !integer || k < nu {
            term *= -quarter / (k * (nu - k));
            total += term;
            if k > nu && term.abs() <= f64::EPSILON * total.abs() {
                break;
            }
            k += 1.0;
        }
        let mut weight = self.singular * z.powi((2.0 * nu) as i32);
        let mut bracket = if integer {
            0.5 * (digamma_pos_int(1) + digamma_pos_int(nu as usize + 1)) - (0.5 * z).ln()
        } else {
            1.0
        };
        let mut k = 1.0;
        loop {
            total += weight * bracket;
            // The bracket changes sign, so a small term alone does not end the series.
            if weight.abs() * bracket.abs().max(1.0) <= f64::EPSILON * total.abs() {
                return total;
            }
            weight *= quarter / (k * (k + nu));
            if integer {
                bracket += 0.5 * (1.0 / k + 1.0 / (k + nu));
            }
            k += 1.0;
        }
    }

    /// The penalty and its first `N − 1` derivatives in `ln κ`, in the basis of the
    /// design: `kernel_nullspace` applied to the kernel columns, unpenalized
    /// polynomial columns after them, then the identifiability transform.
    pub(crate) fn penalties<const N: usize>(
        &self,
        centers: ArrayView2<'_, f64>,
        kernel_nullspace: &Array2<f64>,
        polynomial_block_cols: usize,
        identifiability: Option<&Array2<f64>>,
    ) -> [Array2<f64>; N] {
        let k = centers.nrows();
        let rows: Vec<Vec<[f64; N]>> = (0..k)
            .into_par_iter()
            .map(|i| {
                let distance = |j: usize| {
                    let lag = centers.row(i).into_iter().zip(centers.row(j));
                    stable_euclidean_norm(lag.map(|(a, b)| a - b))
                };
                (0..i).map(|j| self.jet(distance(j))).collect()
            })
            .collect();
        let restrict = |gram: &Array2<f64>, transform: &Array2<f64>| {
            gam_problem::Gauge::from_block_transforms(&[transform.clone()]).restrict_penalty(gram)
        };
        std::array::from_fn(|channel| {
            let mut gram = Array2::<f64>::zeros((k, k));
            for (i, row) in rows.iter().enumerate() {
                for (j, jet) in row.iter().enumerate() {
                    gram[[i, j]] = jet[channel];
                    gram[[j, i]] = jet[channel];
                }
            }
            let kernel_block = restrict(&gram, kernel_nullspace);
            let kernel_cols = kernel_block.nrows();
            let total = kernel_cols + polynomial_block_cols;
            let mut padded = Array2::<f64>::zeros((total, total));
            padded
                .slice_mut(s![..kernel_cols, ..kernel_cols])
                .assign(&kernel_block);
            symmetrize(&match identifiability {
                Some(transform) => restrict(&padded, transform),
                None => padded,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[g(r) − g(0), ∂/∂ln κ, ∂²/∂(ln κ)²]` at `(q, d, m, s, κ, r)`, from the
    /// partial fractions of the spectrum (Riesz and Matérn kernels) in 120-digit
    /// arithmetic. In double precision that form loses every digit at small `κr`.
    const REFERENCE: [(usize, usize, usize, usize, f64, f64, [f64; 3]); 14] = [
        (1, 3, 1, 1, 1.0, 0.001, [-6.62814122867861e-9, 6.6314549678858903e-9, -6.6314569559968613e-9]),
        (1, 3, 1, 1, 1.0, 8.0, [-2.9858236372059526e-2, 7.9764338420034155e-2, -2.0090578104277728e-1]),
        (1, 4, 1, 2, 2.5, 0.12, [-4.8279157414445447e-8, 1.9381117224686729e-7, -7.766878117690844e-7]),
        (1, 4, 1, 2, 2.5, 48.0, [-8.6388692755315903e-6, 5.1818805529293742e-5, -3.1079755218459606e-4]),
        (1, 9, 2, 3, 1.0, 0.001, [-1.9891613229644415e-15, 1.3924129351167511e-14, -9.746890591025469e-14]),
        (1, 9, 2, 3, 1.0, 8.0, [-5.363995167621251e-8, 4.3806172284186238e-7, -3.5206320703517578e-6]),
        (1, 16, 1, 9, 1.0, 0.3, [-4.6092018365842033e-21, 9.219427350144646e-20, -1.8440697664163463e-18]),
        (1, 16, 1, 9, 1.0, 8.0, [-1.7023213012076522e-18, 3.5901192475209741e-17, -7.5469912879040682e-16]),
        (2, 5, 2, 2, 1.0, 0.3, [-2.3671394004656225e-6, 1.1850740364411428e-5, -5.9299247901170863e-5]),
        (2, 5, 2, 2, 1.0, 120.0, [-1.2665441130013409e-3, 8.8131252936120247e-3, -6.1270584980937994e-2]),
        (2, 6, 2, 3, 0.4, 0.0025, [-1.0012193819288328e-8, 8.0097550971481351e-8, -6.4078041027489923e-7]),
        (2, 6, 2, 3, 0.4, 20.0, [-2.8087329860127693e-1, 2.5636384522913962, -2.3109369388927129e+1]),
        (2, 8, 2, 3, 1.0, 0.3, [-1.2489629254741955e-9, 7.5021542818542424e-9, -4.5046593144651359e-8]),
        (2, 8, 2, 3, 1.0, 120.0, [-3.341760259161586e-7, 2.6733958922102205e-6, -2.1387019480023226e-5]),
    ];

    #[test]
    fn pair_kernel_matches_high_precision_values() {
        for (q, d, m, s, kappa, r, expected) in REFERENCE {
            let kernel = DuchonPairKernel::new(q, d, m, s, kappa).expect("an admitted order");
            let jet = kernel.jet::<3>(r);
            assert_eq!(kernel.jet::<1>(r)[0], jet[0]);
            for (order, (value, expected)) in jet.iter().zip(expected).enumerate() {
                assert!(
                    (value / expected - 1.0).abs() < 1.0e-13,
                    "q={q} d={d} m={m} s={s} κ={kappa} r={r}, derivative {order}: \
                     {value:e}, expected {expected:e}"
                );
            }
        }
    }

    #[test]
    fn closed_form_is_used_only_where_the_integral_exists() {
        assert!(DuchonPairKernel::new(1, 3, 1, 1, 1.0).is_some());
        // d + 2q = 4(m + s): the integral diverges at short distances.
        assert!(DuchonPairKernel::new(1, 6, 1, 1, 1.0).is_none());
        // d + 2q = 4m: it diverges at long distances.
        assert!(DuchonPairKernel::new(1, 2, 1, 1, 1.0).is_none());
    }

    /// Two centers of each set are a millionth of the range apart.
    #[test]
    fn penalty_is_positive_semidefinite_for_every_small_admitted_order() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut checked = 0;
        for (q, m) in [(1, 1), (2, 2)] {
            for d in 3..=9_usize {
                for s in 1..=4_usize {
                    let Some(kernel) = DuchonPairKernel::new(q, d, m, s, 1.3) else {
                        continue;
                    };
                    let order = if m == 1 {
                        DuchonNullspaceOrder::Zero
                    } else {
                        DuchonNullspaceOrder::Linear
                    };
                    let mut centers = Array2::from_shape_simple_fn((d + 8, d), &mut uniform);
                    let close = centers.row(0).mapv(|value| value + 1.0e-6);
                    centers.row_mut(1).assign(&close);
                    let z = duchon_kernel_constraint_nullspace(centers.view(), order)
                        .expect("constraint null space");
                    let [penalty] = kernel.penalties::<1>(centers.view(), &z, 0, None);
                    let (eigenvalues, _) = FaerEigh::eigh(&penalty, Side::Lower).expect("eigh");
                    let eigenvalues = eigenvalues.to_vec();
                    // Entries are right to 1e-13 of the largest, at the diagonal of the cube.
                    let [largest] = kernel.jet::<1>((d as f64).sqrt());
                    let assembly = centers.nrows() as f64 * 1.0e-13 * largest.abs();
                    let band =
                        gam_linalg::roundoff::resolved_eigenvalue_band(&eigenvalues, assembly);
                    let lowest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
                    assert!(
                        lowest >= -band,
                        "q={q} d={d} m={m} s={s}: eigenvalue {lowest:e} is below −{band:e}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 20, "only {checked} orders were admitted");
    }
}
