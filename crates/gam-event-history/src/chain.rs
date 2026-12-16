//! Gauss-Hermite–Lagrange representation of one subject's latent chain.
//!
//! The latent state at every node is a product of independent unit-variance
//! atoms. Every density or likelihood-weighted function on the state is
//! carried as its values on an adaptive product Gauss-Hermite grid whose
//! per-axis centre and scale follow the predicted moments. The two operators
//! the chain needs — predict forward across a gap and condition backward
//! across a gap — are Gaussian convolutions. The product of the transition
//! kernel and a Gaussian is again a Gaussian, so each convolution is an
//! expectation under a Gaussian of an interpolated residual, evaluated by
//! Gauss-Hermite quadrature at inner points; this holds for gaps of any size,
//! including gaps far shorter than the grid spacing where direct kernel
//! quadrature fails.
//!
//! Both operators interpolate a logarithm. Forward ([`ForwardKernel`]), the
//! operand is a density, carried by its logarithm: `ln(density / envelope)`
//! is interpolated by the tensor Lagrange polynomial on the nodes (continued
//! beyond the hull by the quadratic through the end nodes), held to the bounds
//! below, and exponentiated at the inner points, so every predicted density is
//! a sum of positive terms and exact for any Gaussian density. Backward, the
//! operand is the logarithm of a smoother residual, bounded and smooth, carried
//! by the not-a-knot cubic spline through the nodes, continued linearly beyond
//! the hull with the end slope. No density is ever a signed interpolant, so
//! neither pass can lose positivity at any order.
//!
//! On Hermite nodes the interpolating polynomial's error grows like `e^{x²/2}`
//! towards the hull edge. A density falls like `e^{−x²}`, so an error of that
//! size in a carried function is harmless, but in the logarithm of a density
//! it is exponentiated, and a tail that comes back too heavy makes the filter
//! diverge (gam#4594). The density has a shape that rules this out. Every
//! chain starts at the stationary law `γ` of the atoms and every node factor
//! `y η − Δ e^η` is concave in the state. The Ornstein-Uhlenbeck transition maps
//! `h = density / γ` to `∫ h(φz + √q u) γ(u) du`, which keeps a log-concave `h`
//! log-concave (Prékopa). So `ln h` is concave, which bounds it between its
//! nodal values from both sides ([`ConcaveBounds`]). The interpolant is spectral
//! where the grid resolves the density, and the bounds hold it where it does not.
//!
//! Everything is generic over a [`JetField`] scalar so the same code yields
//! the value, one directional derivative, or a mixed second directional
//! derivative of every quantity downstream.

use super::cohort::EventHistoryError;
use super::scalar::{add_real, div, exp, ln, recip, sqrt, square};
use gam_math::nested_dual::JetField;

/// Physicists' Gauss-Hermite rule with the derived constants the chain uses.
#[derive(Clone, Debug)]
pub(crate) struct GaussHermite {
    pub order: usize,
    /// Nodes `x_l` of `∫ e^{-x²} f(x) dx ≈ Σ w_l f(x_l)`.
    pub nodes: Vec<f64>,
    /// `w_l / √π`: weights of the standard-normal expectation
    /// `E[f(Z)] = Σ (w_l/√π) f(√2 x_l)`.
    pub normal_weights: Vec<f64>,
    /// `w_l e^{x_l²}`: weights of plain integration `∫ g(x) dx ≈ Σ (w_l e^{x_l²}) g(x_l)`.
    pub plain_weights: Vec<f64>,
    /// Lagrange weights `1 / Π_{m≠i} (x_i − x_m)`, so that
    /// `L_i(x) = lagrange_weights[i] · Π_{m≠i} (x − x_m)`.
    pub lagrange_weights: Vec<f64>,
    /// Second derivatives at the nodes of the cardinal not-a-knot cubic
    /// splines: `spline_second[j * order + m]` is `S_j''(x_m)` for the spline
    /// that is one at node `j` and zero at every other node (all zero below
    /// order four, where the spline is the broken line).
    pub spline_second: Vec<f64>,
    /// `max_x Σ_i |B_i(x)| e^{(x_i² − x²)/2}` of [`Self::forward_basis`] over the
    /// reach `|x| ≤ √2·x_{G−1}` of the forward inner points: how much one
    /// interpolation amplifies nodal errors that are measured against the
    /// square root of the envelope `e^{−x²}`.
    pub interpolation_norm: f64,
}

impl GaussHermite {
    pub fn new(order: usize) -> Result<Self, EventHistoryError> {
        if order == 0 {
            return Err(EventHistoryError::InvalidInput {
                reason: "Gauss-Hermite order must be positive".to_string(),
            });
        }
        let rule = gam_math::quadrature::gauss_hermite_rule(order).map_err(|error| {
            EventHistoryError::NumericalFailure {
                reason: format!("Gauss-Hermite rule of order {order} failed: {error}"),
            }
        })?;
        let sqrt_pi = std::f64::consts::PI.sqrt();
        let nodes = rule.nodes.clone();
        let normal_weights: Vec<f64> = rule.weights.iter().map(|w| w / sqrt_pi).collect();
        let plain_weights: Vec<f64> = rule
            .weights
            .iter()
            .zip(nodes.iter())
            .map(|(w, x)| (w.ln() + x * x).exp())
            .collect();
        let mut lagrange_weights = vec![0.0; order];
        for i in 0..order {
            let mut log_weight = 0.0;
            let mut sign = 1.0;
            for m in 0..order {
                if m != i {
                    let d = nodes[i] - nodes[m];
                    log_weight -= d.abs().ln();
                    if d < 0.0 {
                        sign = -sign;
                    }
                }
            }
            lagrange_weights[i] = sign * log_weight.exp();
        }
        if lagrange_weights.iter().any(|w| !w.is_finite() || *w == 0.0) {
            return Err(EventHistoryError::NumericalFailure {
                reason: format!(
                    "Gauss-Hermite order {order} is too large for the Lagrange product form"
                ),
            });
        }
        // Cardinal not-a-knot cubic splines: one tridiagonal solve per node.
        // The third derivative is continuous at the second and second-to-last
        // nodes, which keeps fourth-order accuracy up to the boundary (a
        // natural spline's zero end curvature is only second-order there).
        let mut spline_second = vec![0.0; order * order];
        if order >= 4 {
            let h: Vec<f64> = nodes.windows(2).map(|w| w[1] - w[0]).collect();
            let last = order - 1;
            for j in 0..order {
                let unit = |m: usize| if m == j { 1.0 } else { 0.0 };
                // Unknowns M_1 ..= M_{order-2}; M_0 and M_last are eliminated
                // through the not-a-knot conditions
                //   M_0 = M_1 (1 + h_0/h_1) − M_2 h_0/h_1,
                //   M_last = M_{last-1} (1 + h_{last-1}/h_{last-2}) − M_{last-2} h_{last-1}/h_{last-2}.
                let interior = order - 2;
                let mut lower = vec![0.0; interior];
                let mut diagonal = vec![0.0; interior];
                let mut upper = vec![0.0; interior];
                let mut rhs = vec![0.0; interior];
                for r in 0..interior {
                    let m = r + 1;
                    rhs[r] = 6.0 * ((unit(m + 1) - unit(m)) / h[m] - (unit(m) - unit(m - 1)) / h[m - 1]);
                    lower[r] = h[m - 1];
                    diagonal[r] = 2.0 * (h[m - 1] + h[m]);
                    upper[r] = h[m];
                }
                let ratio0 = h[0] / h[1];
                diagonal[0] += h[0] * (1.0 + ratio0);
                upper[0] -= h[0] * ratio0;
                let ratio_last = h[last - 1] / h[last - 2];
                diagonal[interior - 1] += h[last - 1] * (1.0 + ratio_last);
                lower[interior - 1] -= h[last - 1] * ratio_last;
                for r in 1..interior {
                    let factor = lower[r] / diagonal[r - 1];
                    diagonal[r] -= factor * upper[r - 1];
                    rhs[r] -= factor * rhs[r - 1];
                }
                let mut second = vec![0.0; interior];
                second[interior - 1] = rhs[interior - 1] / diagonal[interior - 1];
                for r in (0..interior - 1).rev() {
                    second[r] = (rhs[r] - upper[r] * second[r + 1]) / diagonal[r];
                }
                let first = second[0] * (1.0 + ratio0) - second[1] * ratio0;
                let end = second[interior - 1] * (1.0 + ratio_last) - second[interior - 2] * ratio_last;
                spline_second[j * order] = first;
                spline_second[j * order + last] = end;
                for (r, value) in second.into_iter().enumerate() {
                    spline_second[j * order + r + 1] = value;
                }
            }
        }
        let mut rule = Self {
            order,
            nodes,
            normal_weights,
            plain_weights,
            lagrange_weights,
            spline_second,
            interpolation_norm: 1.0,
        };
        rule.interpolation_norm = rule.weighted_norm();
        Ok(rule)
    }

    /// The rounding noise `operators` forward kernels over `axes` interpolated
    /// axes leave in the square root of a density, relative to its peak.
    ///
    /// Each kernel rounds its nodal values by a relative `ε` and interpolates
    /// them. Its inner weights are a convex combination, which amplifies
    /// nothing, and the filter renormalises after every kernel, so the
    /// contributions add along the chain. The noise in the logarithm of a density
    /// that stands at `f` of its peak is this over `√f`.
    pub(crate) fn rounding_noise(&self, axes: usize, operators: usize) -> f64 {
        (0..axes).fold(f64::EPSILON * operators as f64, |noise, _| noise * self.interpolation_norm)
    }

    /// [`Self::interpolation_norm`], sampled densely between consecutive nodes
    /// and over the reach beyond the hull.
    fn weighted_norm(&self) -> f64 {
        const SAMPLES_PER_INTERVAL: usize = 32;
        let reach = std::f64::consts::SQRT_2 * self.nodes[self.order - 1];
        let mut stops = vec![-reach];
        stops.extend(&self.nodes);
        stops.push(reach);
        let mut maximum = 1.0_f64;
        for pair in stops.windows(2) {
            for s in 1..=SAMPLES_PER_INTERVAL {
                let x = pair[0] + (pair[1] - pair[0]) * s as f64 / SAMPLES_PER_INTERVAL as f64;
                let total: f64 = self
                    .forward_basis(&x)
                    .iter()
                    .zip(&self.nodes)
                    .map(|(b, node)| b.abs() * (0.5 * (node * node - x * x)).exp())
                    .sum();
                maximum = maximum.max(total);
            }
        }
        maximum
    }

    /// The nodes and weights of the inner rule over a transition's innovation:
    /// this rule, or one point where the state does not move.
    pub(crate) fn innovation_rule<S: JetField>(&self, transition: &AtomTransition<S>) -> (&[f64], &[f64]) {
        if transition.innovation.value() == 0.0 {
            (&[0.0], &[1.0])
        } else {
            (&self.nodes, &self.normal_weights)
        }
    }

    /// Cardinal not-a-knot cubic spline basis at `xi`: `Σ_j basis[j] f_j` is
    /// the not-a-knot cubic spline through `(x_j, f_j)`, continued linearly
    /// beyond the hull with the spline's end slope.
    ///
    /// This serves the interpolation of a smoother residual (`log β`), a
    /// smooth but non-polynomial function whose degree-`G−1` Lagrange
    /// interpolant on Hermite nodes overshoots by the Lebesgue constant
    /// (thousands, at the orders the certificate reaches) and whose
    /// immediate exponential factors are evaluated exactly elsewhere. A
    /// cubic spline can overshoot the nodal range too, but only by a
    /// bounded factor: the operator norm of cubic spline interpolation is a
    /// small constant independent of the node count (the tests measure it
    /// below three on these nodes), where the Lagrange operator's grows
    /// exponentially. It converges like `h⁴` and is a fixed linear map of
    /// the nodal values, piecewise cubic and `C²` in `xi`, so every
    /// derivative channel of `xi` passes through it as through a polynomial
    /// (the piece selection below reads the value only; the pieces agree in
    /// value, slope and curvature at the nodes).
    pub(crate) fn spline_basis<S: JetField>(&self, xi: &S) -> Vec<S> {
        let g = self.order;
        let value = xi.value();
        let zero = xi.constant_like(0.0);
        if g == 1 {
            return vec![xi.constant_like(1.0)];
        }
        let second = |j: usize, m: usize| self.spline_second[j * g + m];
        // Linear continuation beyond the hull with the spline's end slope:
        // S'(x_0) = (f_1 − f_0)/h − h (2 M_0 + M_1) / 6, and the mirror image
        // at the top.
        if value <= self.nodes[0] || value >= self.nodes[g - 1] {
            let (edge, inner, sign) = if value <= self.nodes[0] {
                (0, 1, 1.0)
            } else {
                (g - 1, g - 2, -1.0)
            };
            let h = (self.nodes[inner] - self.nodes[edge]).abs();
            let offset = add_real(xi, -self.nodes[edge]);
            return (0..g)
                .map(|j| {
                    let at_edge = if j == edge { 1.0 } else { 0.0 };
                    let at_inner = if j == inner { 1.0 } else { 0.0 };
                    let slope = sign
                        * ((at_inner - at_edge) / h
                            - h * (2.0 * second(j, edge) + second(j, inner)) / 6.0);
                    offset.scale(slope).add(&xi.constant_like(at_edge))
                })
                .collect();
        }
        let m = self
            .nodes
            .windows(2)
            .position(|w| value >= w[0] && value <= w[1])
            .unwrap_or(g - 2);
        let h = self.nodes[m + 1] - self.nodes[m];
        let a = add_real(&xi.neg(), self.nodes[m + 1]).scale(1.0 / h);
        let b = add_real(xi, -self.nodes[m]).scale(1.0 / h);
        let c = a.mul(&a).mul(&a).sub(&a).scale(h * h / 6.0);
        let d = b.mul(&b).mul(&b).sub(&b).scale(h * h / 6.0);
        (0..g)
            .map(|j| {
                let mut basis = zero.clone();
                if j == m {
                    basis = basis.add(&a);
                }
                if j == m + 1 {
                    basis = basis.add(&b);
                }
                basis
                    .add(&c.scale(second(j, m)))
                    .add(&d.scale(second(j, m + 1)))
            })
            .collect()
    }

    /// Lagrange basis on the rule's nodes evaluated at `xi`.
    ///
    /// Product form `L_i(x) = w_i Π_{m≠i} (x − x_m)` through prefix and
    /// suffix products. Every channel of the result is a sum of products of
    /// the factors `x − x_m`, so nothing cancels catastrophically when `x`
    /// lies within roundoff of a node — the barycentric quotient is stable in
    /// value there but its derivative channels are differences of terms of
    /// size `1/(x − x_m)²`, and adaptive grids put points exactly on nodes.
    pub(crate) fn lagrange_basis<S: JetField>(&self, xi: &S) -> Vec<S> {
        let g = self.order;
        let factors: Vec<S> = self.nodes.iter().map(|&x| add_real(xi, -x)).collect();
        let one = xi.constant_like(1.0);
        let mut prefix = vec![one.clone(); g + 1];
        for i in 0..g {
            prefix[i + 1] = prefix[i].mul(&factors[i]);
        }
        let mut suffix = vec![one; g + 1];
        for i in (0..g).rev() {
            suffix[i] = suffix[i + 1].mul(&factors[i]);
        }
        (0..g)
            .map(|i| prefix[i].mul(&suffix[i + 1]).scale(self.lagrange_weights[i]))
            .collect()
    }

    /// The forward kernel's basis at `xi`: the Lagrange basis inside the
    /// hull `[x_0, x_{G−1}]` and, beyond it, the cardinal basis of the
    /// quadratic through the three end nodes on that side.
    ///
    /// The forward inner points reach up to `√2·x_{G−1}`, past the last node,
    /// where the degree-`G−1` interpolant is an extrapolation whose overshoot
    /// grows like the leading coefficient times the distance to the power
    /// `G−1`. The end quadratic reads three nodal values with bounded
    /// coefficients, so it is exact for every quadratic (every Gaussian
    /// `ln r`). The two pieces agree in value at the
    /// hull edge (both interpolate the end node), so the basis is continuous
    /// in `xi`. The side is selected by the value alone, and every derivative
    /// channel passes through each piece as through a polynomial.
    pub(crate) fn forward_basis<S: JetField>(&self, xi: &S) -> Vec<S> {
        let g = self.order;
        let value = xi.value();
        if g < 3 || (value >= self.nodes[0] && value <= self.nodes[g - 1]) {
            return self.lagrange_basis(xi);
        }
        let end: [usize; 3] = if value < self.nodes[0] { [0, 1, 2] } else { [g - 1, g - 2, g - 3] };
        let mut basis = vec![xi.constant_like(0.0); g];
        for (a, &i) in end.iter().enumerate() {
            let mut term = xi.constant_like(1.0);
            let mut denominator = 1.0;
            for (b, &m) in end.iter().enumerate() {
                if a != b {
                    term = term.mul(&add_real(xi, -self.nodes[m]));
                    denominator *= self.nodes[i] - self.nodes[m];
                }
            }
            basis[i] = term.scale(1.0 / denominator);
        }
        basis
    }
}

/// One axis of a product grid: centre, scale, node values and plain weights.
#[derive(Clone, Debug)]
pub(crate) struct Axis<S> {
    pub mu: S,
    pub sigma: S,
    /// `z_i = mu + √2 sigma x_i`.
    pub points: Vec<S>,
    /// `√2 sigma · w_i e^{x_i²}`: plain integration weights in `z`.
    pub weights: Vec<S>,
}

/// Product Gauss-Hermite grid over `k` independent axes, axis 0 fastest.
#[derive(Clone, Debug)]
pub(crate) struct Grid<S> {
    pub axes: Vec<Axis<S>>,
    pub order: usize,
    /// `order^k` for axis `k`: the flat stride of each axis.
    pub strides: Vec<usize>,
    /// Product integration weight of every flat point.
    pub weights: Vec<S>,
}

/// `order^axes` with overflow reported instead of wrapped.
pub(crate) fn product_grid_size(order: usize, axes: usize) -> Result<usize, EventHistoryError> {
    let mut size = 1usize;
    for _ in 0..axes {
        size = size.checked_mul(order).ok_or_else(|| EventHistoryError::InvalidInput {
            reason: format!("a product grid of order {order} over {axes} atoms is not representable"),
        })?;
    }
    Ok(size)
}

impl<S: JetField> Grid<S> {
    pub fn new(gh: &GaussHermite, centres: &[S], scales: &[S], like: &S) -> Self {
        let order = gh.order;
        let axes: Vec<Axis<S>> = centres
            .iter()
            .zip(scales.iter())
            .map(|(mu, sigma)| {
                let points = gh
                    .nodes
                    .iter()
                    .map(|&x| mu.add(&sigma.scale(std::f64::consts::SQRT_2 * x)))
                    .collect();
                let weights = gh
                    .plain_weights
                    .iter()
                    .map(|&w| sigma.scale(std::f64::consts::SQRT_2 * w))
                    .collect();
                Axis {
                    mu: mu.clone(),
                    sigma: sigma.clone(),
                    points,
                    weights,
                }
            })
            .collect();
        let mut strides = Vec::with_capacity(axes.len());
        let mut size = 1usize;
        for _ in 0..axes.len() {
            strides.push(size);
            size *= order;
        }
        let mut weights = Vec::with_capacity(size);
        for flat in 0..size {
            let mut w = like.constant_like(1.0);
            let mut rest = flat;
            for axis in &axes {
                let i = rest % order;
                rest /= order;
                w = w.mul(&axis.weights[i]);
            }
            weights.push(w);
        }
        Grid {
            axes,
            order,
            strides,
            weights,
        }
    }

    /// `ln Π_k N(z_k; μ_k, σ_k²)`, the grid's own Gaussian envelope, at every
    /// point.
    pub fn log_envelope(&self, gh: &GaussHermite) -> Vec<S> {
        let log_scales: Vec<S> = self.axes.iter().map(|axis| ln(&axis.sigma)).collect();
        (0..self.size())
            .map(|i| {
                log_scales.iter().enumerate().fold(self.weights[i].constant_like(0.0), |acc, (k, scale)| {
                    let x = gh.nodes[self.index(i, k)];
                    add_real(&acc.sub(scale), -x * x - LOG_SQRT_TWO_PI)
                })
            })
            .collect()
    }

    pub fn dimension(&self) -> usize {
        self.axes.len()
    }

    pub fn size(&self) -> usize {
        self.weights.len()
    }

    /// Coordinate index of flat point `flat` along `axis`.
    #[inline]
    pub fn index(&self, flat: usize, axis: usize) -> usize {
        (flat / self.strides[axis]) % self.order
    }

    /// The `axis` coordinate of flat point `flat`.
    #[inline]
    pub fn coordinate(&self, flat: usize, axis: usize) -> &S {
        &self.axes[axis].points[self.index(flat, axis)]
    }
}

/// Transition of one unit-variance Ornstein–Uhlenbeck atom across a gap of
/// dimensionless length `kappa = rate · gap`: `z' | z ~ N(φ z, 1 − φ²)`.
#[derive(Clone, Debug)]
pub(crate) struct AtomTransition<S> {
    /// `φ = e^{-κ}`.
    pub phi: S,
    /// `q = 1 − φ²`, the innovation variance.
    pub innovation: S,
    /// `dφ/dρ = −κ φ` with `ρ = ln rate`.
    pub dphi: S,
    /// `d²φ/dρ² = κ φ (κ − 1)`.
    pub d2phi: S,
}

impl<S: JetField> AtomTransition<S> {
    pub fn new(kappa: &S) -> Self {
        let k = kappa.value();
        if k == f64::INFINITY {
            return Self {
                phi: kappa.constant_like(0.0),
                innovation: kappa.constant_like(1.0),
                dphi: kappa.constant_like(0.0),
                d2phi: kappa.constant_like(0.0),
            };
        }
        let e = (-k).exp();
        let one_minus_phi = kappa.compose_unary([-(-k).exp_m1(), e, -e, e, -e]);
        // Reconstructing phi as 1-(1-exp(-k)) rounds it to zero near k=38,
        // even though its value and derivatives remain representable.
        let phi = kappa.compose_unary([e, -e, e, -e, e]);
        let innovation = one_minus_phi.mul(&add_real(&phi, 1.0));
        // Keep k*exp(-k) and k²*exp(-k) representable even after exp(-k)
        // underflows. Their derivative stacks follow from Leibniz's rule.
        let (p1, p2) = if k <= 1.0 {
            (k * e, k * k * e)
        } else {
            ((k.ln() - k).exp(), (2.0 * k.ln() - k).exp())
        };
        let dphi = kappa.compose_unary([
            -p1,
            p1 - e,
            2.0 * e - p1,
            p1 - 3.0 * e,
            4.0 * e - p1,
        ]);
        let d2phi = kappa.compose_unary([
            p2 - p1,
            -p2 + 3.0 * p1 - e,
            p2 - 5.0 * p1 + 4.0 * e,
            -p2 + 7.0 * p1 - 9.0 * e,
            p2 - 9.0 * p1 + 16.0 * e,
        ]);
        Self {
            phi,
            innovation,
            dphi,
            d2phi,
        }
    }
}

/// `ln √(2π)`.
pub(crate) const LOG_SQRT_TWO_PI: f64 = 0.918_938_533_204_672_8;

/// `ln N(x; mean, variance)` as a scalar.
pub(crate) fn log_normal_density<S: JetField>(x: &S, mean: &S, variance: &S) -> S {
    let d = x.sub(mean);
    let quad = div(&square(&d), variance).scale(-0.5);
    add_real(&quad.add(&ln(variance).scale(-0.5)), -LOG_SQRT_TWO_PI)
}

/// `ln` of the standard normal density of every atom at every point of
/// `grid`: the stationary prior every chain starts from.
pub(crate) fn log_standard_prior<S: JetField>(grid: &Grid<S>, like: &S) -> Vec<S> {
    (0..grid.size())
        .map(|i| {
            (0..grid.dimension()).fold(like.constant_like(0.0), |acc, k| {
                let z = grid.coordinate(i, k);
                add_real(&acc.sub(&square(z).scale(0.5)), -LOG_SQRT_TWO_PI)
            })
        })
        .collect()
}

/// The Gaussian transition across one gap, from a filtered density on `from`
/// to the grid `to`, evaluated one target point at a time.
///
/// Per axis `z' | z ~ N(φz, q)`. Write the filtered density against the
/// envelope `e = N(μ, σ²)` of `from` as `α(z) = e(z) r(z)`. The product of the
/// kernel and the envelope is `N(z'; φμ, τ²) N(z; m(z'), σ² q/τ²)` with
/// `τ² = φ²σ² + q`, so
///
/// ```text
/// p̂(z') = ∫ N(z'; φz, q) α(z) dz = N(z'; φμ, τ²) · E[r(z) | z'],
/// ```
///
/// an expectation under a Gaussian whose standardised coordinate on `from`
/// is `centre + √(q/τ²) x` at Gauss-Hermite node `x`, with
/// `centre = φσ(z' − φμ)/(τ²√2)`.
///
/// The source density arrives split ([`SplitDensity`]) as `ln α = s + f`,
/// with `f` the node log-likelihood factors conditioned on since the last
/// gap. `f` is not polynomial in `z`: past an event with a large loading its
/// compensator `−Δ e^{a z}` is a wall that falls by orders of magnitude
/// across the hull, and the polynomial through the nodes oscillates between
/// them by as much (on a unit grid at order 21 with `a = 2`, `Δ e^{b} = 0.3`,
/// one event and `φ = e^{−0.4}`, interpolating `ln α` whole puts the largest
/// `ln p̂` at `+164`, where no predicted density can exceed
/// `sup α / φ = e^{0.18}`). `f` is an explicit formula, so it is evaluated
/// exactly at every inner point; only `ln r = s − ln e` is interpolated.
///
/// The ratio enters through its logarithm: `ln r` is carried on the nodes of
/// `from` by the tensor product of [`GaussHermite::forward_basis`], `f` is
/// added at the inner points, and the sum is exponentiated there. Every inner
/// weight is then positive,
/// the predicted density is a log-sum-exp of them, and the representation
/// cannot lose positivity at any order. Inside the hull the basis is the
/// Lagrange interpolant, exact whenever `ln r` is a polynomial of degree
/// below the order. The inner points reach past the last node (up to
/// `√2·x_{G−1}`), and there each axis continues by the quadratic through its
/// three end nodes instead of extrapolating the degree-`G−1` polynomial.
/// Everywhere the interpolant is held to the bounds the log-concavity of the
/// density puts on it ([`ConcaveBounds`]). The prediction is exact for every
/// Gaussian `α` no wider than the stationary law (`ln r` is then quadratic),
/// whatever its centre and spread relative to the grid.
///
/// Normalising the inner weights of target point `z'_j` gives `ŵ_{jl}`, the
/// quadrature rule of the law of `z` given `z'_j` and the data so far. A
/// conditional expectation `E[f(z) | z'_j]` of a function carried on `from`
/// is `Σ_l ŵ_{jl} f̃(z_{jl})` with `f̃` its Lagrange interpolant
/// ([`Self::transfer`]); a polynomial in the inner coordinates and the
/// innovation is evaluated at them exactly ([`Self::innovation_moment`]).
/// Nothing of size `|to| × |from|` is formed: each target row is built,
/// used and dropped.
///
/// Axis `k` has `M_k` inner points: the order `G`, or one where the atom does not
/// move across the gap ([`GaussHermite::innovation_rule`]).
pub(crate) struct ForwardKernel<S> {
    order: usize,
    /// `ln r` on the points of `from`.
    log_ratio: Vec<S>,
    /// `bases[k][(j_k M_k + l) G + i] = B_i(raw_{k, j_k, l})`: the forward
    /// basis of `from` ([`GaussHermite::forward_basis`]) at the inner points
    /// of target coordinate `j_k`.
    bases: Vec<Vec<S>>,
    bounds: ConcaveBounds<S>,
    /// `ln N(z'_{j_k}; φμ, τ²)` per axis, `[k][j_k]`.
    log_gauss: Vec<Vec<S>>,
    /// The standardised innovation `u = (z' − φz)/√q` at every inner point,
    /// `[k][j_k M_k + l]`.
    innovations: Vec<Vec<S>>,
    /// The source coordinate `z` of every inner point, `[k][j_k M_k + l]`.
    coordinates: Vec<Vec<S>>,
    /// `Σ_k ln(w_{l_k}/√π)` per flat inner point, axis 0 fastest.
    log_inner_weights: Vec<f64>,
    /// The explicit factor `f` of the source density, evaluated at the inner
    /// points of each row.
    factor: LogFactor<S>,
}

/// The bounds a log-concave density puts on its interpolated log ratio.
///
/// `ln h = ln(α/γ)` is concave (see the module docs). Along one axis, at `x`
/// between the nodes `x_i` and `x_{i+1}`, it lies on or above their chord and on
/// or below the lines through the two node pairs beside them; beyond an end node
/// it lies on or below the line through the end pair. The kernel interpolates
/// `ln r = ln h + ln(γ/e)`, and `ln(γ/e)` is a quadratic with coefficient
/// `κ = 1 − σ²` in the standardised coordinate, so in terms of `ln r` the line
/// through a pair becomes the parabola `line(x) + κ (x − x_i)(x − x_{i+1})`. A
/// concave function restricted to a line is concave, so the bounds hold at
/// every stage of an axis-by-axis interpolation.
pub(crate) struct ConcaveBounds<S> {
    nodes: Vec<f64>,
    /// The standardised source coordinate of every inner point,
    /// `[k][j_k M_k + l]`.
    standardised: Vec<Vec<S>>,
    /// `κ` per axis.
    curvature: Vec<S>,
}

impl<S: JetField> ConcaveBounds<S> {
    /// The bounds at inner point `row` of `axis`; `None` where there is no pair
    /// of nodes to bound with.
    fn at(&self, axis: usize, row: usize) -> Option<InnerBounds<'_, S>> {
        let nodes = &self.nodes;
        let g = nodes.len();
        if g < 2 {
            return None;
        }
        let x = &self.standardised[axis][row];
        let curvature = &self.curvature[axis];
        let at = x.value();
        let line = |pair: usize| {
            let (left, right) = (at - nodes[pair], at - nodes[pair + 1]);
            PairLine {
                pair,
                weight: left / (nodes[pair + 1] - nodes[pair]),
                bend: curvature.value() * left * right,
            }
        };
        let i = nodes[1..g - 1].partition_point(|&node| node <= at);
        let inside = at >= nodes[0] && at <= nodes[g - 1];
        let beside = if inside {
            [i.checked_sub(1).map(line), (i + 2 < g).then(|| line(i + 1))]
        } else {
            [None, None]
        };
        Some(InnerBounds { nodes, x, curvature, chord: line(i), beside, inside })
    }
}

/// The line through the node pair `(pair, pair + 1)` at one inner point, plus
/// the quadratic that turns it into a bound on `ln r` ([`ConcaveBounds`]).
struct PairLine {
    pair: usize,
    weight: f64,
    bend: f64,
}

impl PairLine {
    fn value<'f, S: JetField + 'f>(&self, f: &impl Fn(usize) -> &'f S) -> f64 {
        let left = f(self.pair).value();
        left + (f(self.pair + 1).value() - left) * self.weight + self.bend
    }
}

/// [`ConcaveBounds`] at one inner point, for every line of the axis.
struct InnerBounds<'a, S> {
    nodes: &'a [f64],
    x: &'a S,
    curvature: &'a S,
    /// Through the pair around the point, or the end pair beyond the hull.
    chord: PairLine,
    beside: [Option<PairLine>; 2],
    inside: bool,
}

impl<S: JetField> InnerBounds<'_, S> {
    /// What replaces the interpolant `value` of the nodal values `f`: `None`
    /// while it is within `√ε` of its bounds.
    ///
    /// The margin keeps the derivative channels of a resolved value. A function
    /// that is linear along the axis meets its bounds with equality, and there
    /// rounding alone would trade the interpolant's curvature for a line's. An
    /// atom of zero loading is such a function, and its curvature in the loading
    /// is what the rank decision reads. The margin is fixed because the rounding
    /// grows like `e^{x²/2}` towards the hull edge, where the bounds are needed.
    fn replacement<'f>(&self, f: impl Fn(usize) -> &'f S, value: f64) -> Option<S>
    where
        S: 'f,
    {
        let own = self.chord.value(&f);
        let (lower, upper) = if self.inside {
            let beside = self.beside.iter().flatten().map(|line| (line.value(&f), line.pair)).fold(
                (f64::INFINITY, self.chord.pair),
                |least, bound| if bound.0 < least.0 { bound } else { least },
            );
            // Nodal values that rounding left short of concave leave no room.
            (own, if beside.0 < own { (own, self.chord.pair) } else { beside })
        } else {
            (f64::NEG_INFINITY, (own, self.chord.pair))
        };
        let margin = f64::EPSILON.sqrt();
        let (pair, margin) = if value > upper.0 + margin {
            (upper.1, margin)
        } else if value < lower - margin {
            (self.chord.pair, -margin)
        } else {
            return None;
        };
        let left = add_real(self.x, -self.nodes[pair]);
        let right = add_real(self.x, -self.nodes[pair + 1]);
        let rise = f(pair + 1).sub(f(pair)).scale(1.0 / (self.nodes[pair + 1] - self.nodes[pair]));
        let bound = f(pair).add(&rise.mul(&left)).add(&self.curvature.mul(&left).mul(&right));
        Some(add_real(&bound, margin))
    }
}

/// One mark's Poisson node term `y η − Δ e^{η}` with `η = b + Σ_k a_k z_k`,
/// as a function of the latent state.
#[derive(Clone, Debug)]
pub(crate) struct FactorMark<S> {
    /// The event count `y`; its term is absent when zero.
    pub count: f64,
    /// `ln Δ`, or `None` where the mark has no compensator at this node.
    pub log_exposure: Option<f64>,
    /// The centred baseline `b`.
    pub base: S,
    /// The loadings `a_k`, one per atom.
    pub loadings: Vec<S>,
}

impl<S: JetField> FactorMark<S> {
    /// `η` at every point of the tensor product of `axes`, axis 0 fastest.
    ///
    /// The axis contributions `a_k z_k` are tabulated once and summed in log
    /// space. Exponentiating them separately can produce `0 · ∞` for a finite
    /// combined rate.
    pub fn log_rates(&self, axes: &[&[S]]) -> impl Iterator<Item = S> + '_ {
        let tables: Vec<Vec<S>> = axes
            .iter()
            .zip(self.loadings.iter())
            .map(|(axis, a)| axis.iter().map(|z| a.mul(z)).collect())
            .collect();
        let size: usize = axes.iter().map(|axis| axis.len()).product();
        (0..size).map(move |mut rest| {
            tables.iter().fold(self.base.clone(), |eta, table| {
                let at = rest % table.len();
                rest /= table.len();
                eta.add(&table[at])
            })
        })
    }

    /// The term at log rate `eta`, and its compensator `Δ e^η` where the mark
    /// has one.
    pub fn term(&self, eta: &S) -> (S, Option<S>) {
        let counted = if self.count == 0.0 { eta.constant_like(0.0) } else { eta.scale(self.count) };
        let compensator = self.log_exposure.map(|log_exposure| exp(&add_real(eta, log_exposure)));
        (compensator.as_ref().map_or_else(|| counted.clone(), |c| counted.sub(c)), compensator)
    }
}

/// A sum of node log-likelihood terms plus a constant, as an explicit
/// function of the latent state `z`: `Σ_marks (y η − Δ e^{η}) + c`.
#[derive(Clone, Debug)]
pub(crate) struct LogFactor<S> {
    pub marks: Vec<FactorMark<S>>,
    pub constant: S,
}

impl<S: JetField> LogFactor<S> {
    /// The factor that is identically zero.
    pub fn zero(like: &S) -> Self {
        Self { marks: Vec::new(), constant: like.constant_like(0.0) }
    }

    /// This factor plus the constant `c`.
    pub fn shifted(&self, c: &S) -> Self {
        Self { marks: self.marks.clone(), constant: self.constant.add(c) }
    }

    /// The sum of this factor and `other`.
    pub fn joined(&self, other: &Self) -> Self {
        let mut marks = self.marks.clone();
        marks.extend(other.marks.iter().cloned());
        Self { marks, constant: self.constant.add(&other.constant) }
    }

    /// The factor at every point of the tensor product of `axes`, axis 0
    /// fastest.
    pub fn on_tensor(&self, axes: &[&[S]]) -> Vec<S> {
        let size: usize = axes.iter().map(|axis| axis.len()).product();
        let mut out = vec![self.constant.clone(); size];
        for mark in &self.marks {
            for (value, eta) in out.iter_mut().zip(mark.log_rates(axes)) {
                *value = value.add(&mark.term(&eta).0);
            }
        }
        out
    }
}

/// A filtered log density split as `ln α(z) = s(z) + f(z)`: a smooth part
/// `s` carried by its values on the density's grid, and the node
/// log-likelihood factors `f` conditioned on since the last gap, kept as the
/// explicit function they are. The forward kernel interpolates only `s`;
/// `f` is evaluated exactly wherever the kernel needs it.
#[derive(Clone, Debug)]
pub(crate) struct SplitDensity<S> {
    /// `s` at the points of the density's grid.
    pub smooth: Vec<S>,
    pub factor: LogFactor<S>,
}

impl<S: JetField> SplitDensity<S> {
    /// `ln α` carried whole by its grid values, with no explicit factor.
    pub fn whole(log_alpha: &[S]) -> Self {
        Self { smooth: log_alpha.to_vec(), factor: LogFactor::zero(&log_alpha[0]) }
    }
}

impl<S: JetField> ForwardKernel<S> {
    pub fn new(
        gh: &GaussHermite,
        from: &Grid<S>,
        density: &SplitDensity<S>,
        to: &Grid<S>,
        transitions: &[AtomTransition<S>],
    ) -> Self {
        let g = gh.order;
        let atoms = from.dimension();
        // ln r_i = s_i − ln e(z_i).
        let log_ratio: Vec<S> =
            density.smooth.iter().zip(from.log_envelope(gh).iter()).map(|(s, e)| s.sub(e)).collect();
        let mut bases = Vec::with_capacity(atoms);
        let mut log_gauss = Vec::with_capacity(atoms);
        let mut innovations = Vec::with_capacity(atoms);
        let mut coordinates = Vec::with_capacity(atoms);
        let mut standardised = Vec::with_capacity(atoms);
        let mut curvature = Vec::with_capacity(atoms);
        for (axis, transition) in transitions.iter().enumerate() {
            let old = &from.axes[axis];
            let new = &to.axes[axis];
            let phi = &transition.phi;
            let q = &transition.innovation;
            let root_q = if q.value() == 0.0 { q.constant_like(0.0) } else { sqrt(q) };
            let tau2 = square(phi).mul(&square(&old.sigma)).add(q);
            let inv_tau2 = recip(&tau2);
            let ratio = if q.value() == 0.0 { q.constant_like(0.0) } else { sqrt(&q.mul(&inv_tau2)) };
            let phi_mu = phi.mul(&old.mu);
            // The standardised innovation at inner node `x` of target point `z'`:
            // with `z = μ + √2 σ (centre + ratio·x)` and `d = z' − φμ`,
            //   z' − φz = d q/τ² − φ √2 σ √(q/τ²) x,
            // so `u = (z' − φz)/√q = d √q/τ² − φ √2 σ x/τ`. Forming `z' − φz` as
            // a difference would cancel to roundoff at small `q` (a short gap or
            // a slow atom) and dividing by `√q` would amplify that roundoff
            // without bound; the closed form is exact in the limit.
            let u_slope = phi
                .mul(&old.sigma)
                .mul(&sqrt(&inv_tau2))
                .scale(-std::f64::consts::SQRT_2);
            let u_offset_factor = root_q.mul(&inv_tau2);
            let spread = old.sigma.scale(std::f64::consts::SQRT_2);
            let mut axis_bases = Vec::with_capacity(g * g * g);
            let mut axis_gauss = Vec::with_capacity(g);
            let mut axis_innovations = Vec::with_capacity(g * g);
            let mut axis_coordinates = Vec::with_capacity(g * g);
            let mut axis_standardised = Vec::with_capacity(g * g);
            for j in 0..g {
                let d = new.points[j].sub(&phi_mu);
                axis_gauss.push(log_normal_density(&new.points[j], &phi_mu, &tau2));
                let centre = phi
                    .mul(&old.sigma)
                    .mul(&d)
                    .mul(&inv_tau2)
                    .scale(1.0 / std::f64::consts::SQRT_2);
                let u_offset = d.mul(&u_offset_factor);
                for &x in gh.innovation_rule(transition).0 {
                    let raw = centre.add(&ratio.scale(x));
                    axis_bases.extend(gh.forward_basis(&raw));
                    axis_innovations.push(u_offset.add(&u_slope.scale(x)));
                    axis_coordinates.push(old.mu.add(&spread.mul(&raw)));
                    axis_standardised.push(raw);
                }
            }
            bases.push(axis_bases);
            log_gauss.push(axis_gauss);
            innovations.push(axis_innovations);
            coordinates.push(axis_coordinates);
            standardised.push(axis_standardised);
            curvature.push(add_real(&square(&old.sigma).neg(), 1.0));
        }
        Self {
            order: g,
            log_ratio,
            bases,
            bounds: ConcaveBounds { nodes: gh.nodes.clone(), standardised, curvature },
            log_gauss,
            innovations,
            coordinates,
            log_inner_weights: log_inner_weights(gh, transitions),
            factor: density.factor.clone(),
        }
    }

    /// Axis-`k` coordinate index of flat target point `j`.
    fn target_index(&self, j: usize, k: usize) -> usize {
        (j / self.order.pow(k as u32)) % self.order
    }

    /// The log of every inner term of target point `j`, `ln r` interpolated at
    /// its inner points being `at_inner`.
    fn terms(&self, j: usize, at_inner: &[S]) -> Vec<S> {
        self.factor
            .on_tensor(&inner_axes(self.order, &self.coordinates, j))
            .iter()
            .zip(at_inner)
            .zip(&self.log_inner_weights)
            .map(|((f, r), &w)| add_real(&r.add(f), w))
            .collect()
    }

    /// The log predicted density at every point of the target grid.
    pub fn log_predicted(&self) -> Vec<S> {
        let mut out = vec![self.log_ratio[0].constant_like(0.0); self.log_ratio.len()];
        interpolate_at_inner_points(self.order, &self.bases, &self.log_ratio, Some(&self.bounds), |j, at_inner| {
            out[j] = self.log_gauss.iter().enumerate().fold(
                log_sum_exp(&self.terms(j, at_inner)),
                |acc, (k, gauss)| acc.add(&gauss[self.target_index(j, k)]),
            );
        });
        out
    }

    /// Hand `visit` every target point `j` with its normalised inner weights
    /// `ŵ_{j·}`, axis 0 fastest.
    pub fn for_each_row(&self, mut visit: impl FnMut(usize, &[S])) {
        interpolate_at_inner_points(self.order, &self.bases, &self.log_ratio, Some(&self.bounds), |j, at_inner| {
            let terms = self.terms(j, at_inner);
            let log_mass = log_sum_exp(&terms);
            let weights: Vec<S> = terms.iter().map(|t| exp(&t.sub(&log_mass))).collect();
            visit(j, &weights);
        });
    }

    /// Row `j` of the conditional-expectation operator: `Σ_i M_{ji} f(z_i)` is
    /// `E[f(z) | z'_j]` for `f` carried by its values on `from`, with
    /// `M_{ji} = Σ_l ŵ_{jl} Π_k B_{i_k}(raw_{k, j_k, l_k})`. The inner weights
    /// are contracted one axis at a time against the transposed per-axis
    /// bases, using O(G^K) transient storage.
    pub fn transfer(&self, j: usize, weights: &[S]) -> Vec<S> {
        let g = self.order;
        let zero = weights[0].constant_like(0.0);
        let mut cur = weights.to_vec();
        let mut stride = 1;
        for (k, basis) in self.bases.iter().enumerate() {
            let inner = basis.len() / (g * g);
            let first = self.target_index(j, k) * inner;
            let mut next = vec![zero.clone(); cur.len() / inner * g];
            for (block, weights) in cur.chunks_exact(stride * inner).enumerate() {
                for i in 0..g {
                    for at in 0..stride {
                        next[at + stride * (i + g * block)] = (0..inner).fold(zero.clone(), |acc, l| {
                            acc.add(&basis[(first + l) * g + i].mul(&weights[at + stride * l]))
                        });
                    }
                }
            }
            cur = next;
            stride *= g;
        }
        cur
    }

    /// The per-axis marginals of a row's inner weights, `[k][l_k]`.
    pub fn axis_marginals(&self, weights: &[S]) -> Vec<Vec<S>> {
        let mut stride = 1;
        self.coordinates
            .iter()
            .map(|table| {
                let inner = table.len() / self.order;
                let mut marginal = vec![weights[0].constant_like(0.0); inner];
                for (l, w) in weights.iter().enumerate() {
                    let at = l / stride % inner;
                    marginal[at] = marginal[at].add(w);
                }
                stride *= inner;
                marginal
            })
            .collect()
    }

    /// `E[u_k^b z_k^a | z'_j]` from the axis-`k` marginal of row `j`, with the
    /// innovation and the source coordinate evaluated at the inner points
    /// exactly.
    pub fn innovation_moment(&self, j: usize, marginal: &[S], k: usize, b: usize, a: usize) -> S {
        let base = self.target_index(j, k) * marginal.len();
        let mut acc = marginal[0].constant_like(0.0);
        for (l, w) in marginal.iter().enumerate() {
            let mut term = w.clone();
            for _ in 0..b {
                term = term.mul(&self.innovations[k][base + l]);
            }
            for _ in 0..a {
                term = term.mul(&self.coordinates[k][base + l]);
            }
            acc = acc.add(&term);
        }
        acc
    }
}

/// `Σ_k ln(w_{l_k}/√π)` of every flat inner point, axis 0 fastest.
pub(crate) fn log_inner_weights<S: JetField>(gh: &GaussHermite, transitions: &[AtomTransition<S>]) -> Vec<f64> {
    transitions.iter().fold(vec![0.0], |weights, transition| {
        let (_, rule) = gh.innovation_rule(transition);
        rule.iter().flat_map(|w| weights.iter().map(|acc| acc + w.ln())).collect()
    })
}

/// The inner coordinates of grid point `point` on every axis, from the tables
/// `[k][i_k M_k + l]` of a grid of order `order`.
pub(crate) fn inner_axes<S>(order: usize, tables: &[Vec<S>], point: usize) -> Vec<&[S]> {
    let mut rest = point;
    tables
        .iter()
        .map(|table| {
            let inner = table.len() / order;
            let first = rest % order * inner;
            rest /= order;
            &table[first..first + inner]
        })
        .collect()
}

/// The backward inner points `ζ = φ_k z_{i_k} + √(2 q_k) x_l` of every point of
/// `from`, `[k][i_k M_k + l]`.
pub(crate) fn backward_inner_points<S: JetField>(
    gh: &GaussHermite,
    from: &Grid<S>,
    transitions: &[AtomTransition<S>],
) -> Vec<Vec<S>> {
    transitions
        .iter()
        .zip(&from.axes)
        .map(|(transition, axis)| {
            let q = &transition.innovation;
            let spread = if q.value() == 0.0 { q.constant_like(0.0) } else { sqrt(&q.scale(2.0)) };
            let (nodes, _) = gh.innovation_rule(transition);
            axis.points
                .iter()
                .map(|z| transition.phi.mul(z))
                .flat_map(|centre| nodes.iter().map(|&x| centre.add(&spread.scale(x))).collect::<Vec<_>>())
                .collect()
        })
        .collect()
}

/// The cardinal natural cubic spline basis of `to` (linear beyond its hull) at
/// the inner points `inner[k][i M_k + l]`: `bases[k][(i M_k + l) G + j]` for
/// target basis `j` along axis `k`.
pub(crate) fn backward_axis_bases<S: JetField>(
    gh: &GaussHermite,
    to: &Grid<S>,
    inner: &[Vec<S>],
) -> Vec<Vec<S>> {
    inner
        .iter()
        .zip(&to.axes)
        .map(|(points, axis)| {
            let inverse_scale = recip(&axis.sigma.scale(std::f64::consts::SQRT_2));
            points
                .iter()
                .flat_map(|zeta| gh.spline_basis(&zeta.sub(&axis.mu).mul(&inverse_scale)))
                .collect()
        })
        .collect()
}

/// The tensor-product interpolant of `values` (on a grid, axis 0 fastest) at
/// the inner points of every grid point, held to `bounds` where the function has
/// them. `visit` receives the grid point and the values at its inner points,
/// axis 0 fastest.
///
/// One axis is contracted at a time, and grid points that share their leading
/// coordinates share those contractions: `O(G^{2K+1})` products for the whole
/// grid at most, `O(K G^K)` storage, and no `G^{2K}` kernel.
pub(crate) fn interpolate_at_inner_points<S: JetField>(
    order: usize,
    bases: &[Vec<S>],
    values: &[S],
    bounds: Option<&ConcaveBounds<S>>,
    mut visit: impl FnMut(usize, &[S]),
) {
    let mut stages = vec![values.to_vec()];
    for step in 0..values.len() {
        // Axis 0 turns slowest, so only the axes from the first that turned are
        // contracted again.
        let (mut period, mut stride, mut inner_stride, mut point) = (values.len(), 1, 1, 0);
        for (axis, basis) in bases.iter().enumerate() {
            let inner = basis.len() / (order * order);
            period /= order;
            let coordinate = step / period % order;
            if step % period == 0 {
                let rows = coordinate * inner..(coordinate + 1) * inner;
                let next = interpolate_axis(
                    &basis[rows.start * order..rows.end * order],
                    order,
                    &stages[axis],
                    inner_stride,
                    rows.map(|row| bounds.and_then(|bounds| bounds.at(axis, row))).collect(),
                );
                stages.truncate(axis + 1);
                stages.push(next);
            }
            point += coordinate * stride;
            stride *= order;
            inner_stride *= inner;
        }
        visit(point, &stages[bases.len()]);
    }
}

/// `values` with the axis of stride `stride` interpolated from its `order`
/// nodes to the inner points: row `l` of `basis` weights the nodes at inner
/// point `l`, and `bounds[l]` holds the result there.
fn interpolate_axis<S: JetField>(
    basis: &[S],
    order: usize,
    values: &[S],
    stride: usize,
    bounds: Vec<Option<InnerBounds<'_, S>>>,
) -> Vec<S> {
    let mut out = vec![values[0].constant_like(0.0); values.len() / order * bounds.len()];
    let blocks = out.chunks_exact_mut(stride * bounds.len());
    for (nodes, inner) in values.chunks_exact(stride * order).zip(blocks) {
        for ((line, weights), bounds) in
            inner.chunks_exact_mut(stride).zip(basis.chunks_exact(order)).zip(&bounds)
        {
            for (weight, node) in weights.iter().zip(nodes.chunks_exact(stride)) {
                for (value, f) in line.iter_mut().zip(node) {
                    *value = value.add(&weight.mul(f));
                }
            }
            if let Some(bounds) = bounds {
                for (at, value) in line.iter_mut().enumerate() {
                    if let Some(bound) = bounds.replacement(|j| &nodes[at + stride * j], value.value()) {
                        *value = bound;
                    }
                }
            }
        }
    }
    out
}

/// `ln Σ exp(terms)`, stabilised by the largest value.
///
/// A sum of no mass is `-inf`, and it is returned as one. Stabilising by the
/// largest value divides through by `exp(shift)`, which is the identity only
/// while `shift` is finite: when every term is `-inf` the shift is `-inf` too,
/// `t - shift` is `inf - inf`, and the stabilised sum is NaN. That NaN then
/// travels — a filter's log normaliser, a predicted log density, a smoothed
/// marginal's mass — and every consumer downstream reports it instead of the
/// condition that produced it, which is a node whose whole grid holds no mass.
/// Returning the value the sum has removes the NaN and leaves that condition
/// to be reported by whoever cares that it is not finite.
pub(crate) fn log_sum_exp<S: JetField>(terms: &[S]) -> S {
    let shift = terms
        .iter()
        .map(|t| t.value())
        .fold(f64::NEG_INFINITY, f64::max);
    if !shift.is_finite() {
        // Every term is `-inf` (no mass), or one is `+inf` or NaN and the sum
        // is that. Either way the stabilised form cannot be formed and the
        // answer is the shift itself.
        return terms[0].constant_like(shift);
    }
    let sum = terms
        .iter()
        .fold(terms[0].constant_like(0.0), |acc, t| acc.add(&exp(&add_real(t, -shift))));
    add_real(&ln(&sum), shift)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_math::roundoff::accumulation_growth;

    /// A sum of no mass is `-inf`, and a sum of some mass is unchanged by the
    /// empty case being handled.
    ///
    /// The stabilised form divides through by `exp(max)`, which is the
    /// identity only while the max is finite. With every term `-inf` the max
    /// is `-inf`, `t - max` is `inf - inf`, and the old form returned NaN for
    /// a quantity whose value is `-inf`. Five event-history tests reported
    /// that NaN through a filter's log normaliser rather than the condition
    /// that produced it.
    #[test]
    fn a_log_sum_exp_of_no_mass_is_minus_infinity_not_a_nan() {
        let empty = log_sum_exp(&[f64::NEG_INFINITY; 4]);
        assert!(
            empty == f64::NEG_INFINITY,
            "a sum of four terms of no mass reads {empty}, and the sum of four zeros is zero"
        );
        // One term carrying mass is the whole sum, however many do not.
        let one = log_sum_exp(&[f64::NEG_INFINITY, -3.25, f64::NEG_INFINITY]);
        assert!(
            (one - -3.25).abs() <= f64::EPSILON * 3.25,
            "a sum whose only mass is exp(-3.25) reads {one}"
        );
        // The ordinary case is untouched: `ln(e^a + e^b)` to the rounding of
        // both routes to it. A logarithm turns its argument's RELATIVE rounding
        // into ABSOLUTE error (`d ln s = ds/s`), so each route is off by the
        // relative rounding of the sum it forms (an `exp`, an add and the `exp`
        // of the other term, or the shift the stabilised form makes) plus the
        // log's own `ε|ln s|`. The bar is both routes' share, in absolute units:
        // here `s ≈ 1.0019` and `ln s ≈ 0.0019`, so a bar relative to `ln s`
        // alone asks for 500 times the digits the sum carries.
        let (a, b) = (-1.5_f64, -0.25_f64);
        let both = log_sum_exp(&[a, b]);
        let exact = (a.exp() + b.exp()).ln();
        assert!(
            (both - exact).abs() <= 2.0 * accumulation_growth(4) * (1.0 + exact.abs()),
            "ln(e^{a} + e^{b}) reads {both}, against {exact}"
        );
    }
}
