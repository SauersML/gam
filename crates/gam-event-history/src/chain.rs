//! Gauss-Hermite–Lagrange representation of one subject's latent chain.
//!
//! The latent state at every node is a set of unit-variance atoms, independent
//! before any event is seen. Every density or likelihood-weighted function on the
//! state is carried as its values on an adaptive product Gauss-Hermite grid whose
//! centre and axes follow the predicted mean and covariance. The two operators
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
//! is interpolated by the tensor Lagrange polynomial on the nodes (which gives
//! way, over one node gap past the hull, to the quadratic through the end nodes),
//! held to the bounds below, and exponentiated at the inner points, so every predicted density is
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
use super::scalar::{Jet, add_real, div, exp, ln, recip, sqrt, square};
use gam_math::nested_dual::JetField;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};
use std::ops::Range;

/// Physicists' Gauss-Hermite rule with the derived constants the chain uses.
#[derive(Clone, Debug)]
pub(crate) struct GaussHermite {
    pub order: usize,
    /// Nodes `x_l` of `∫ e^{-x²} f(x) dx ≈ Σ w_l f(x_l)`.
    pub nodes: Vec<f64>,
    /// The nodes and the weights `w_l / √π` of the standard-normal expectation
    /// `E[f(Z)] = Σ (w_l/√π) f(√2 x_l)`, for every rule of one point up to this
    /// one's order ([`Self::normal_rule`]).
    pub normal_rules: Vec<(Vec<f64>, Vec<f64>)>,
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
        let rule_of = |order: usize| {
            gam_math::quadrature::gauss_hermite_rule(order).map_err(|error| EventHistoryError::NumericalFailure {
                reason: format!("Gauss-Hermite rule of order {order} failed: {error}"),
            })
        };
        let sqrt_pi = std::f64::consts::PI.sqrt();
        let normal_rules = (1..=order)
            .map(|points| {
                let rule = rule_of(points)?;
                Ok((rule.nodes.clone(), rule.weights.iter().map(|w| w / sqrt_pi).collect()))
            })
            .collect::<Result<Vec<_>, EventHistoryError>>()?;
        let rule = rule_of(order)?;
        let nodes = rule.nodes.clone();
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
            normal_rules,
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
        let reach = SQRT_2 * self.nodes[self.order - 1];
        let mut stops = vec![-reach];
        stops.extend(&self.nodes);
        stops.push(reach);
        let samples: Vec<f64> = stops
            .windows(2)
            .flat_map(|pair| {
                (1..=SAMPLES_PER_INTERVAL)
                    .map(|s| pair[0] + (pair[1] - pair[0]) * s as f64 / SAMPLES_PER_INTERVAL as f64)
            })
            .collect();
        let mut totals = vec![0.0; samples.len()];
        for (row, node) in self.forward_basis(&samples, 0).chunks_exact(samples.len()).zip(&self.nodes) {
            for ((total, b), x) in totals.iter_mut().zip(row).zip(&samples) {
                *total += b.abs() * (0.5 * (node * node - x * x)).exp();
            }
        }
        totals.into_iter().fold(1.0, f64::max)
    }

    /// The nodes and weights of the standard-normal rule for a function carried on a
    /// grid, over a law `spread` times as wide as the grid's own: one point where the
    /// state does not move, and at most this rule's.
    ///
    /// After `m` points the error is `m!/(2m)! · spread^{2m}` times the function's
    /// derivative of order `2m`. The rule is the shortest that leaves no more than
    /// this one does at unit spread, and no more than a rounding. Three points are
    /// the fewest that integrate the degree-four innovation moments.
    pub(crate) fn normal_rule(&self, spread: f64) -> (&[f64], &[f64]) {
        if spread == 0.0 {
            return (&[0.0], &[1.0]);
        }
        let left = |points: usize, spread: f64| {
            (1..=points).map(|m| spread * spread / (2 * (2 * m - 1)) as f64).product::<f64>()
        };
        let allowed = left(self.order, 1.0).min(f64::EPSILON);
        let points = (3..self.order).find(|&m| left(m, spread) <= allowed).unwrap_or(self.order);
        let (nodes, weights) = &self.normal_rules[points - 1];
        (nodes, weights)
    }

    /// Cardinal not-a-knot cubic spline basis: `Σ_j S_j(x) f_j` is the not-a-knot
    /// cubic spline through `(x_j, f_j)`, continued linearly beyond the hull with
    /// the spline's end slope. The table is laid out as [`Self::lagrange_basis`]'s.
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
    /// the nodal values, piecewise cubic and `C²`: the pieces agree in value,
    /// slope and curvature at the nodes.
    pub(crate) fn spline_basis(&self, xs: &[f64], order: usize) -> Vec<f64> {
        let (g, points) = (self.order, xs.len());
        let mut basis = vec![0.0; (order + 1) * g * points];
        let second = |j: usize, m: usize| self.spline_second[j * g + m];
        for (at, &x) in xs.iter().enumerate() {
            let mut put = |k: usize, j: usize, value: f64| {
                if k <= order {
                    basis[(k * g + j) * points + at] = value;
                }
            };
            if g == 1 {
                put(0, 0, 1.0);
                continue;
            }
            // Linear continuation beyond the hull with the spline's end slope:
            // S'(x_0) = (f_1 − f_0)/h − h (2 M_0 + M_1) / 6, and the mirror image
            // at the top.
            if x <= self.nodes[0] || x >= self.nodes[g - 1] {
                let (edge, inner, sign) = if x <= self.nodes[0] { (0, 1, 1.0) } else { (g - 1, g - 2, -1.0) };
                let h = (self.nodes[inner] - self.nodes[edge]).abs();
                for j in 0..g {
                    let at_edge = if j == edge { 1.0 } else { 0.0 };
                    let at_inner = if j == inner { 1.0 } else { 0.0 };
                    let slope = sign
                        * ((at_inner - at_edge) / h - h * (2.0 * second(j, edge) + second(j, inner)) / 6.0);
                    put(0, j, (x - self.nodes[edge]) * slope + at_edge);
                    put(1, j, slope);
                }
                continue;
            }
            let m = self.nodes[1..g - 1].partition_point(|&node| node < x);
            let h = self.nodes[m + 1] - self.nodes[m];
            // On the piece, `f_m a + f_{m+1} b + (h²/6)(M_m (a³ − a) + M_{m+1} (b³ − b))`
            // with `a` falling and `b` rising by `1/h`.
            let piece = |a: f64, slope: f64| {
                let cubic = [a * a * a - a, (3.0 * a * a - 1.0) * slope, 3.0 * a * slope * slope, slope * slope * slope];
                ([a, slope, 0.0, 0.0], cubic.map(|c| c * h * h / 6.0))
            };
            let (falling, below) = piece((self.nodes[m + 1] - x) / h, -1.0 / h);
            let (rising, above) = piece((x - self.nodes[m]) / h, 1.0 / h);
            for k in 0..4 {
                for j in 0..g {
                    let own = if j == m { falling[k] } else if j == m + 1 { rising[k] } else { 0.0 };
                    put(k, j, below[k] * second(j, m) + above[k] * second(j, m + 1) + own);
                }
            }
        }
        basis
    }

    /// The Lagrange basis on the rule's nodes at every one of `xs`, as Taylor
    /// coefficients about each: with `n` points, coefficient `k ≤ order` of node
    /// `i`'s function at point `p` is at `[(k · G + i) · n + p]`.
    ///
    /// The nodes are real, so a reading at a jet point needs no jet arithmetic here
    /// ([`InnerPoints::read`]).
    pub(crate) fn lagrange_basis(&self, xs: &[f64], order: usize) -> Vec<f64> {
        product_basis(&self.nodes, &self.lagrange_weights, xs, order)
    }

    /// The forward kernel's basis at `x`: the Lagrange basis inside the
    /// hull `[x_0, x_{G−1}]` and, beyond it, the cardinal basis of the
    /// quadratic through the three end nodes on that side.
    ///
    /// The forward inner points reach up to `√2·x_{G−1}`, past the last node,
    /// where the degree-`G−1` interpolant is an extrapolation whose overshoot
    /// grows like the leading coefficient times the distance to the power
    /// `G−1`. The end quadratic reads three nodal values with bounded
    /// coefficients, so it is exact for every quadratic (every Gaussian
    /// `ln r`). Over one node gap past the edge the basis passes from the first piece
    /// to the second with two continuous derivatives. An inner point crosses the edge
    /// as the coefficients move, and a basis with a kink there leaves a step in the
    /// slope of the marginal likelihood that no Newton solve gets below.
    pub(crate) fn forward_basis(&self, xs: &[f64], order: usize) -> Vec<f64> {
        let (g, points) = (self.order, xs.len());
        let mut basis = self.lagrange_basis(xs, order);
        if g < 3 {
            return basis;
        }
        for (first, edge, inner) in [(0, 0, 1), (g - 3, g - 1, g - 2)] {
            // The points past this edge, and how many node gaps past it they lie.
            let rate = 1.0 / (self.nodes[edge] - self.nodes[inner]);
            let gaps = |at: usize| (xs[at] - self.nodes[edge]) * rate;
            let past: Vec<usize> = (0..points).filter(|&at| gaps(at) > 0.0).collect();
            if past.is_empty() {
                continue;
            }
            let ends = &self.nodes[first..first + 3];
            let weights = [0, 1, 2].map(|i| {
                1.0 / (0..3).filter(|&m| m != i).map(|m| ends[i] - ends[m]).product::<f64>()
            });
            let end = product_basis(ends, &weights, &past.iter().map(|&at| xs[at]).collect::<Vec<_>>(), order);
            for (p, &at) in past.iter().enumerate() {
                let u = gaps(at);
                // The quadratic's share `u³(10 − 15u + 6u²)`, as Taylor coefficients in `x`.
                let share = if u < 1.0 {
                    [
                        u.powi(3) * (10.0 - 15.0 * u + 6.0 * u * u),
                        30.0 * (u * (1.0 - u)).powi(2) * rate,
                        30.0 * u * (1.0 - u) * (1.0 - 2.0 * u) * rate.powi(2),
                        10.0 * (1.0 - 6.0 * u * (1.0 - u)) * rate.powi(3),
                        15.0 * (2.0 * u - 1.0) * rate.powi(4),
                    ]
                } else {
                    [1.0, 0.0, 0.0, 0.0, 0.0]
                };
                for (k, i) in (0..=order).rev().flat_map(|k| (0..g).map(move |i| (k, i))) {
                    let slot = |k: usize| (k * g + i) * points + at;
                    basis[slot(k)] = (0..=k)
                        .map(|m| {
                            let whole = basis[slot(k - m)];
                            let quadratic = if (first..first + 3).contains(&i) {
                                end[((k - m) * 3 + i - first) * past.len() + p]
                            } else {
                                0.0
                            };
                            (f64::from(m == 0) - share[m]) * whole + share[m] * quadratic
                        })
                        .sum();
                }
            }
        }
        basis
    }
}

/// The Lagrange basis on `nodes`, laid out as [`GaussHermite::lagrange_basis`]:
/// `L_i(x) = w_i Π_{m≠i} (x − x_m)` with `w_i = weights[i] = 1 / Π_{m≠i} (x_i − x_m)`,
/// through prefix and suffix products.
///
/// Every coefficient is a sum of products of the factors `x − x_m`, so nothing
/// cancels catastrophically when `x` lies within roundoff of a node — the
/// barycentric quotient is stable in value there but its derivatives are
/// differences of terms of size `1/(x − x_m)²`, and adaptive grids put points
/// exactly on nodes. The points run innermost: every loop over them is a plain
/// vector operation.
fn product_basis(nodes: &[f64], weights: &[f64], xs: &[f64], order: usize) -> Vec<f64> {
    let (terms, points) = (order + 1, xs.len());
    // `p(t) ← (x − x_m + t) p(t)` at every point.
    let extend = |series: &mut [f64], node: f64| {
        for k in (0..terms).rev() {
            let (lower, upper) = series.split_at_mut(k * points);
            for (value, x) in upper.iter_mut().zip(xs) {
                *value *= x - node;
            }
            if k > 0 {
                for (value, below) in upper.iter_mut().zip(&lower[(k - 1) * points..]) {
                    *value += below;
                }
            }
        }
    };
    let one = || {
        let mut series = vec![0.0; terms * points];
        series[..points].fill(1.0);
        series
    };
    let row = |k: usize, i: usize| (k * nodes.len() + i) * points..(k * nodes.len() + i + 1) * points;
    let mut basis = vec![0.0; terms * nodes.len() * points];
    let mut before = one();
    for (i, &node) in nodes.iter().enumerate() {
        for (k, series) in before.chunks_exact(points).enumerate() {
            basis[row(k, i)].copy_from_slice(series);
        }
        extend(&mut before, node);
    }
    let mut after = one();
    let mut sums = vec![0.0; points];
    for (i, (&node, &weight)) in nodes.iter().zip(weights).enumerate().rev() {
        for k in (0..terms).rev() {
            sums.fill(0.0);
            for m in 0..=k {
                let factors = basis[row(m, i)].iter().zip(&after[(k - m) * points..]);
                for (sum, (a, b)) in sums.iter_mut().zip(factors) {
                    *sum += a * b;
                }
            }
            for (value, sum) in basis[row(k, i)].iter_mut().zip(&sums) {
                *value = sum * weight;
            }
        }
        extend(&mut after, node);
    }
    basis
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

/// `start + Σ_c slopes[c] x_c` for each of `starts` at every point `x` of the product
/// of `rules`, the start fastest, then axis 0.
fn affine<S: JetField>(starts: Vec<S>, slopes: &[S], rules: &[&[f64]]) -> Vec<S> {
    slopes.iter().zip(rules).fold(starts, |sums, (slope, rule)| {
        let mut next = Vec::with_capacity(sums.len() * rule.len());
        for &x in *rule {
            let step = slope.scale(x);
            next.extend(sums.iter().map(|sum| sum.add(&step)));
        }
        next
    })
}

/// How many centres a kernel takes at once when each has `points` inner points: one
/// table serves them all, and with three atoms the `G^6` points are never all held.
fn batch(points: usize) -> usize {
    (1024 / points).max(1)
}

/// The latent states `z = centre + √2 F x`, with `x` over the product of one rule
/// per axis (axis 0 fastest) and `F` stored row-major, atoms by axes.
pub(crate) struct States<'a, S> {
    pub centre: &'a [S],
    pub factor: &'a [S],
    pub rules: &'a [&'a [f64]],
}

impl<S: JetField> States<'_, S> {
    fn size(&self) -> usize {
        self.rules.iter().map(|rule| rule.len()).product()
    }

    /// `base + Σ_k a_k z_k` at every state.
    fn along(&self, base: &S, a: &[S]) -> impl Iterator<Item = S> + use<S> {
        let axes = self.rules.len();
        let start = a.iter().zip(self.centre).fold(base.clone(), |sum, (a, z)| sum.add(&a.mul(z)));
        let slopes: Vec<S> = (0..axes)
            .map(|c| {
                a.iter()
                    .enumerate()
                    .fold(base.constant_like(0.0), |sum, (k, a)| sum.add(&a.mul(&self.factor[k * axes + c])))
                    .scale(SQRT_2)
            })
            .collect();
        affine(vec![start], &slopes, self.rules).into_iter()
    }
}

/// The atoms in the order a grid's axes take them: static atoms first, each group
/// in its own order. A static atom's state is known across a gap, and with those
/// axes first the others are conditioned on it by substitution
/// ([`SourceGivenTarget`]).
pub(crate) fn axis_order<S: JetField>(rates: &[S]) -> Vec<usize> {
    let mut atoms: Vec<usize> = (0..rates.len()).collect();
    atoms.sort_by_key(|&k| rates[k].value() != 0.0);
    atoms
}

/// `left · right` for row-major matrices whose shared dimension is `inner`.
pub(crate) fn product<S: JetField>(left: &[S], right: &[S], inner: usize) -> Vec<S> {
    if inner == 0 {
        return Vec::new();
    }
    let columns = right.len() / inner;
    let zero = left[0].constant_like(0.0);
    left.chunks_exact(inner)
        .flat_map(|row| {
            (0..columns)
                .map(|c| {
                    row.iter().enumerate().fold(zero.clone(), |sum, (m, x)| sum.add(&x.mul(&right[m * columns + c])))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The transpose of a square row-major matrix.
pub(crate) fn transposed<S: Clone>(matrix: &[S], width: usize) -> Vec<S> {
    (0..matrix.len()).map(|at| matrix[at % width * width + at / width].clone()).collect()
}

/// `F` with `F Fᵀ` the `covariance`, atoms by axes: zero right of axis `c` in the
/// row of the atom `atoms[c]`.
pub(crate) fn covariance_factor<S: JetField>(covariance: &[S], atoms: &[usize]) -> Vec<S> {
    let width = atoms.len();
    let mut factor: Vec<S> = covariance.iter().map(|x| x.constant_like(0.0)).collect();
    for (c, &pivot) in atoms.iter().enumerate() {
        for &row in &atoms[c..] {
            let rest = (0..c).fold(covariance[row * width + pivot].clone(), |rest, m| {
                rest.sub(&factor[row * width + m].mul(&factor[pivot * width + m]))
            });
            factor[row * width + c] = if row == pivot { sqrt(&rest) } else { div(&rest, &factor[pivot * width + c]) };
        }
    }
    factor
}

/// `F⁻¹`, axes by atoms, for the triangular `F` of [`covariance_factor`].
fn inverse_factor<S: JetField>(factor: &[S], atoms: &[usize]) -> Vec<S> {
    let width = atoms.len();
    let mut inverse: Vec<S> = factor.iter().map(|x| x.constant_like(0.0)).collect();
    for (c, &column) in atoms.iter().enumerate() {
        inverse[c * width + column] = recip(&factor[column * width + c]);
        for (r, &row) in atoms.iter().enumerate().skip(c + 1) {
            let sum = (c..r).fold(factor[row * width].constant_like(0.0), |sum, m| {
                sum.sub(&factor[row * width + m].mul(&inverse[m * width + column]))
            });
            inverse[r * width + column] = div(&sum, &factor[row * width + r]);
        }
    }
    inverse
}

/// The lower-triangular `F` with `F Fᵀ` the inverse of `precision`, without
/// forming that inverse: `precision = Wᵀ W` with `W` lower triangular, and
/// `F = W⁻¹`.
pub(crate) fn precision_factor<S: JetField>(precision: &[S], width: usize) -> Vec<S> {
    let mut root: Vec<S> = precision.iter().map(|x| x.constant_like(0.0)).collect();
    for j in (0..width).rev() {
        for i in (0..=j).rev() {
            let rest = (j + 1..width).fold(precision[i * width + j].clone(), |rest, m| {
                rest.sub(&root[m * width + i].mul(&root[m * width + j]))
            });
            root[j * width + i] = if i == j { sqrt(&rest) } else { div(&rest, &root[j * width + j]) };
        }
    }
    inverse_factor(&root, &(0..width).collect::<Vec<_>>())
}

/// Product Gauss-Hermite grid in the whitened coordinates of a Gaussian envelope
/// `N(μ, F Fᵀ)`: `z = μ + √2 F x` over the product of the rule's nodes, axis 0
/// fastest.
///
/// The axes follow the joint covariance because the atoms' own axes can miss the
/// density altogether. Marks see the atoms through weighted sums `a · z`, so two
/// atoms that load on one mark are pinned in one direction and free in the other,
/// and their joint law is a ridge. On axes of the atoms' marginal spreads the
/// ridge is narrower than the node spacing: nothing between the nodes holds the
/// interpolant, its error compounds along the chain, and a likelihood of a few
/// dozen nats came out wrong by hundreds, worse at order 21 than at order 11
/// (gam#4594).
#[derive(Clone, Debug)]
pub(crate) struct Grid<S> {
    /// `μ`, by atom.
    pub centre: Vec<S>,
    /// `F`, atoms by axes, as [`covariance_factor`] lays it out.
    pub factor: Vec<S>,
    /// The order in which the axes take the atoms ([`axis_order`]).
    pub atoms: Vec<usize>,
    /// The rule's nodes, the same on every axis.
    nodes: Vec<f64>,
    /// Atom `k`'s coordinate at flat point `i`, `[k · size + i]`.
    points: Vec<S>,
    /// Plain integration weight of every flat point.
    pub weights: Vec<S>,
}

impl<S: JetField> Grid<S> {
    pub fn new(gh: &GaussHermite, centre: Vec<S>, factor: Vec<S>, atoms: Vec<usize>, like: &S) -> Self {
        let axes = atoms.len();
        let rules = vec![gh.nodes.as_slice(); axes];
        let points = (0..axes)
            .flat_map(|k| {
                let steps: Vec<S> = factor[k * axes..(k + 1) * axes].iter().map(|f| f.scale(SQRT_2)).collect();
                affine(vec![centre[k].clone()], &steps, &rules)
            })
            .collect();
        let volume = atoms
            .iter()
            .enumerate()
            .fold(like.constant_like(1.0), |volume, (c, &k)| volume.mul(&factor[k * axes + c].scale(SQRT_2)));
        let weights = (0..axes).fold(vec![1.0], |weights, _| {
            gh.plain_weights.iter().flat_map(|w| weights.iter().map(move |acc| acc * w)).collect()
        });
        let weights = weights.iter().map(|&w| volume.scale(w)).collect();
        Self { centre, factor, atoms, nodes: gh.nodes.clone(), points, weights }
    }

    /// The grid of the stationary law of every atom.
    pub fn standard(gh: &GaussHermite, atoms: Vec<usize>, like: &S) -> Self {
        let axes = atoms.len();
        let mut factor = vec![like.constant_like(0.0); axes * axes];
        for (c, &k) in atoms.iter().enumerate() {
            factor[k * axes + c] = like.constant_like(1.0);
        }
        Self::new(gh, vec![like.constant_like(0.0); axes], factor, atoms, like)
    }

    /// The grid of another Gaussian over the same axes.
    pub fn at(&self, gh: &GaussHermite, centre: Vec<S>, covariance: &[S]) -> Self {
        let factor = covariance_factor(covariance, &self.atoms);
        Self::new(gh, centre, factor, self.atoms.clone(), &self.weights[0])
    }

    /// The grid of this grid's Gaussian given `readings`.
    pub fn given(&self, gh: &GaussHermite, readings: &Readings<S>) -> Self {
        let axes = self.dimension();
        let law = GivenReadings::new(readings, &self.factor, axes);
        let (shift, _) = law.at(&self.centre);
        let centre = self.centre.iter().zip(product(&self.factor, &shift, axes)).map(|(m, step)| m.add(&step)).collect();
        Self::new(gh, centre, product(&self.factor, &law.spread, axes), self.atoms.clone(), &self.weights[0])
    }

    /// This grid moved to `centre`.
    pub fn recentred(&self, gh: &GaussHermite, centre: Vec<S>) -> Self {
        Self::new(gh, centre, self.factor.clone(), self.atoms.clone(), &self.weights[0])
    }

    /// `ln N(z; μ, F Fᵀ)`, the grid's own Gaussian envelope, at every point.
    pub fn log_envelope(&self) -> Vec<S> {
        let axes = self.dimension();
        let peak = self.atoms.iter().enumerate().fold(self.weights[0].constant_like(0.0), |peak, (c, &k)| {
            add_real(&peak.sub(&ln(&self.factor[k * axes + c])), -LOG_SQRT_TWO_PI)
        });
        (0..self.size())
            .map(|i| {
                let mut rest = i;
                let square: f64 = (0..axes)
                    .map(|_| {
                        let x = self.nodes[rest % self.nodes.len()];
                        rest /= self.nodes.len();
                        x * x
                    })
                    .sum();
                add_real(&peak, -square)
            })
            .collect()
    }

    /// One rule per axis, for [`Self::states`].
    pub fn rules(&self) -> Vec<&[f64]> {
        vec![self.nodes.as_slice(); self.dimension()]
    }

    /// The grid's points as [`States`] over its own `rules`.
    pub fn states<'a>(&'a self, rules: &'a [&'a [f64]]) -> States<'a, S> {
        States { centre: &self.centre, factor: &self.factor, rules }
    }

    pub fn dimension(&self) -> usize {
        self.atoms.len()
    }

    pub fn size(&self) -> usize {
        self.weights.len()
    }

    /// Atom `k`'s coordinate at flat point `flat`.
    #[inline]
    pub fn coordinate(&self, flat: usize, k: usize) -> &S {
        &self.points[k * self.size() + flat]
    }

    /// The state at flat point `flat`, by atom.
    pub fn state(&self, flat: usize) -> Vec<S> {
        (0..self.dimension()).map(|k| self.coordinate(flat, k).clone()).collect()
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
}

impl<S: JetField> AtomTransition<S> {
    pub fn new(kappa: &S) -> Self {
        let k = kappa.value();
        if k == f64::INFINITY {
            return Self {
                phi: kappa.constant_like(0.0),
                innovation: kappa.constant_like(1.0),
            };
        }
        let e = (-k).exp();
        let one_minus_phi = kappa.compose_unary([-(-k).exp_m1(), e, -e, e, -e]);
        // Reconstructing phi as 1-(1-exp(-k)) rounds it to zero near k=38,
        // even though its value and derivatives remain representable.
        let phi = kappa.compose_unary([e, -e, e, -e, e]);
        let innovation = one_minus_phi.mul(&add_real(&phi, 1.0));
        Self { phi, innovation }
    }
}

/// `ln √(2π)`.
pub(crate) const LOG_SQRT_TWO_PI: f64 = 0.918_938_533_204_672_8;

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

/// `Φ V Φ + Q`: the covariance across one gap of a state of covariance `V`.
pub(crate) fn predicted_covariance<S: JetField>(covariance: &[S], transitions: &[AtomTransition<S>]) -> Vec<S> {
    let width = transitions.len();
    (0..covariance.len())
        .map(|at| {
            let (i, j) = (at / width, at % width);
            let carried = transitions[i].phi.mul(&covariance[at]).mul(&transitions[j].phi);
            if i == j { carried.add(&transitions[i].innovation) } else { carried }
        })
        .collect()
}

/// `√q`, and an exact zero where the atom does not move: the root has no
/// derivative there, and none is needed.
fn innovation_root<S: JetField>(transition: &AtomTransition<S>) -> S {
    let q = &transition.innovation;
    if q.value() == 0.0 { q.constant_like(0.0) } else { sqrt(q) }
}

/// The law of the state before a gap given the state `z'` after it, in the
/// whitened coordinates `y` of the earlier state's Gaussian law `z = μ + F y`,
/// `y ~ N(0, I)`: `y | z' ~ N(gain (z' − Φμ), M Mᵀ)`.
///
/// With `A = Q^{−1/2} Φ F` the precision of `y` given `z'` is `I + AᵀA`, whose
/// inverse is factored without cancellation however short the gap. An atom that
/// does not move (`q = 0`) gives its own state away. Its axes come first
/// ([`axis_order`]), so those coordinates follow by substitution, have no
/// spread, and the moving atoms are conditioned on what is left.
pub(crate) struct SourceGivenTarget<S> {
    /// Axes by atoms.
    pub gain: Vec<S>,
    /// `M`, axes by axes and lower triangular.
    pub factor: Vec<S>,
}

impl<S: JetField> SourceGivenTarget<S> {
    pub fn new(factor: &[S], atoms: &[usize], transitions: &[AtomTransition<S>]) -> Self {
        let width = atoms.len();
        let still = atoms.iter().take_while(|&&k| transitions[k].innovation.value() == 0.0).count();
        let mut gain = inverse_factor(factor, atoms);
        let zero = |like: &S| like.constant_like(0.0);
        for entry in &mut gain[still * width..] {
            *entry = entry.constant_like(0.0);
        }
        let mut spread: Vec<S> = factor.iter().map(zero).collect();
        let moving = &atoms[still..];
        let free = moving.len();
        if free > 0 {
            // `A` over the moving atoms and their own axes.
            let steps: Vec<S> = moving
                .iter()
                .map(|&k| div(&transitions[k].phi, &innovation_root(&transitions[k])))
                .collect();
            let scaled: Vec<S> = moving
                .iter()
                .zip(&steps)
                .flat_map(|(&k, step)| factor[k * width + still..(k + 1) * width].iter().map(|f| step.mul(f)))
                .collect();
            let mut precision = product(&transposed(&scaled, free), &scaled, free);
            for c in 0..free {
                precision[c * free + c] = add_real(&precision[c * free + c], 1.0);
            }
            let root = precision_factor(&precision, free);
            // `(I + AᵀA)⁻¹ Aᵀ Q^{−1/2}`, from the left.
            let reach = product(&transposed(&root, free), &transposed(&scaled, free), free);
            let reach = product(&root, &reach, free);
            for c in 0..free {
                let row = (still + c) * width;
                spread[row + still..row + width].clone_from_slice(&root[c * free..(c + 1) * free]);
                for (i, &k) in moving.iter().enumerate() {
                    let weight = div(&reach[c * free + i], &innovation_root(&transitions[k]));
                    // What the still atoms' coordinates already put into `z'_k`.
                    for &known in &atoms[..still] {
                        let carried = (0..still).fold(zero(&weight), |sum, m| {
                            sum.add(&factor[k * width + m].mul(&gain[m * width + known]))
                        });
                        gain[row + known] = gain[row + known].sub(&weight.mul(&transitions[k].phi).mul(&carried));
                    }
                    gain[row + k] = weight;
                }
            }
        }
        Self { gain, factor: spread }
    }
}

/// Points at which a function carried by its nodal values on a grid is read:
/// `centre + M x` in the grid's standardised coordinates for each of some centres, `x`
/// over the product of one rule per axis. The centre runs fastest, then axis 0.
///
/// `M` is lower triangular, so axis `c`'s coordinate depends on `x_0 … x_c`
/// alone. The axes are contracted in that order, which costs `O(G^{K+1})` a
/// reading and never forms the `G^K × G^K` map.
pub(crate) struct InnerPoints<S> {
    order: usize,
    centres: usize,
    /// The coordinate on each axis, per centre and `(x_0 … x_c)`.
    standardised: Vec<Vec<S>>,
    /// The basis of the axis's nodes at each of those coordinates, as the Taylor
    /// tables of [`GaussHermite::lagrange_basis`] to order `S::ORDER`.
    bases: Vec<Vec<f64>>,
}

impl<S: Jet> InnerPoints<S> {
    fn new(
        order: usize,
        centres: &[impl AsRef<[S]>],
        factor: &[S],
        rules: &[&[f64]],
        basis: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Self {
        let width = rules.len();
        let standardised: Vec<Vec<S>> = (0..width)
            .map(|c| {
                let starts = centres.iter().map(|centre| centre.as_ref()[c].clone()).collect();
                affine(starts, &factor[c * width..=c * width + c], &rules[..=c])
            })
            .collect();
        let bases = standardised
            .iter()
            .map(|axis| basis(&axis.iter().map(JetField::value).collect::<Vec<_>>()))
            .collect();
        Self { order, centres: centres.len(), standardised, bases }
    }

    /// `values` at the points. With `curvature`, `values` is the log ratio of a
    /// log-concave density and every reading is held to [`ConcaveBounds`].
    ///
    /// A point is its value plus a nilpotent offset `δ`, so a reading is the finite
    /// sum `Σ_k δ^k Σ_i b_{ki} f_i` with real `b_{ki}`: one product of jets per
    /// order, where a basis held in jets takes four per node. `δ^k` leaves of its
    /// factor the channels of order up to `ORDER − k`, and only those are summed.
    fn read(&self, nodes: &[f64], values: &[S], curvature: Option<&[S]>) -> Vec<S> {
        let zero = values[0].constant_like(0.0);
        let mut current = values.to_vec();
        let mut stride = 1;
        for (c, (points, bases)) in self.standardised.iter().zip(&self.bases).enumerate() {
            let bounds: Vec<Option<ConcaveBounds<'_, S>>> =
                points.iter().map(|x| curvature.and_then(|kappa| ConcaveBounds::at(nodes, x, &kappa[c]))).collect();
            let offsets: Vec<S> = points.iter().map(|x| x.with_value(0.0)).collect();
            let mut next = Vec::with_capacity(current.len() / (stride * self.order) * points.len());
            for block in current.chunks_exact(stride * self.order) {
                let mut readings = vec![zero.clone(); points.len()];
                for (k, table) in bases.chunks_exact(self.order * points.len()).enumerate().rev() {
                    if k < S::ORDER {
                        for (reading, offset) in readings.iter_mut().zip(&offsets) {
                            *reading = reading.mul(offset);
                        }
                    }
                    for (row, f) in table.chunks_exact(points.len()).zip(block.chunks_exact(stride)) {
                        // On the first axis every point reads the same nodal value.
                        if let [f] = f {
                            for (reading, b) in readings.iter_mut().zip(row) {
                                reading.accumulate(f, *b, S::ORDER - k);
                            }
                            continue;
                        }
                        for (readings, row) in readings.chunks_exact_mut(stride).zip(row.chunks_exact(stride)) {
                            for ((reading, b), f) in readings.iter_mut().zip(row).zip(f) {
                                reading.accumulate(f, *b, S::ORDER - k);
                            }
                        }
                    }
                }
                next.extend(readings.into_iter().zip(&bounds).enumerate().map(|(at, (reading, bounds))| {
                    let node = |i: usize| &block[at % stride + stride * i];
                    match bounds {
                        Some(bounds) => bounds.hold(node, reading),
                        None => reading,
                    }
                }));
            }
            current = next;
            stride = points.len();
        }
        current
    }

    /// The transpose of the unbounded [`Self::read`]: the weight each node gets from
    /// `weights` at each centre's points, the centre fastest.
    fn spread(&self, weights: &[S]) -> Vec<S> {
        let zero = weights[0].constant_like(0.0);
        let mut current = weights.to_vec();
        for (c, (points, bases)) in self.standardised.iter().zip(&self.bases).enumerate().rev() {
            let stride = if c == 0 { self.centres } else { self.standardised[c - 1].len() };
            let offsets: Vec<S> = points.iter().map(|x| x.with_value(0.0)).collect();
            let mut next = vec![zero.clone(); current.len() / points.len() * stride * self.order];
            for (weights, nodes) in current.chunks_exact(points.len()).zip(next.chunks_exact_mut(stride * self.order)) {
                let mut shares = weights.to_vec();
                for (k, table) in bases.chunks_exact(self.order * points.len()).enumerate() {
                    if k > 0 {
                        for (share, offset) in shares.iter_mut().zip(&offsets) {
                            *share = share.mul(offset);
                        }
                    }
                    for (row, nodes) in table.chunks_exact(points.len()).zip(nodes.chunks_exact_mut(stride)) {
                        for (shares, row) in shares.chunks_exact(stride).zip(row.chunks_exact(stride)) {
                            for ((node, share), b) in nodes.iter_mut().zip(shares).zip(row) {
                                node.accumulate(share, *b, S::ORDER);
                            }
                        }
                    }
                }
            }
            current = next;
        }
        current
    }
}

/// The inner rules for a law of factor `factor` in a grid's standardised
/// coordinates, axes by axes: each axis's nodes, and `Σ_c ln(w_{l_c}/√π)` of every
/// flat inner point.
///
/// The spread is read in the grid's units, not the state's. A density's ratio to
/// its envelope varies on the envelope's scale, which informative nodes make much
/// narrower than the stationary law.
fn inner_rules<'a, S: JetField>(gh: &'a GaussHermite, factor: &[S], axes: usize) -> (Vec<&'a [f64]>, Vec<f64>) {
    (0..axes).fold((Vec::new(), vec![0.0]), |(mut rules, log_weights), c| {
        let spread = (0..axes).map(|r| factor[r * axes + c].value().powi(2)).sum::<f64>().sqrt();
        let (nodes, weights) = gh.normal_rule(spread);
        rules.push(nodes);
        let log_weights = weights.iter().flat_map(|w| log_weights.iter().map(|acc| acc + w.ln())).collect();
        (rules, log_weights)
    })
}

/// The Gaussian transition across one gap, from a filtered density on `from`
/// to the grid `to`, evaluated a batch of target points at a time.
///
/// `z' | z ~ N(Φz, Q)`. Write the filtered density against the envelope
/// `e = N(μ, F Fᵀ)` of `from` as `α(z) = e(z) r(z)`. The product of the kernel and
/// the envelope is `N(z'; Φμ, T) p(z | z')` with `T = Φ F Fᵀ Φ + Q`, so
///
/// ```text
/// p̂(z') = ∫ N(z'; Φz, Q) α(z) dz = N(z'; Φμ, T) · E[r(z) | z'],
/// ```
///
/// an expectation under the Gaussian of [`SourceGivenTarget`].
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
/// weight is then positive, the predicted density is a log-sum-exp of them, and
/// the representation cannot lose positivity at any order. Inside the hull the
/// basis is the Lagrange interpolant, exact whenever `ln r` is a polynomial of
/// degree below the order. The inner points reach past the last node, and there
/// each axis continues by the quadratic through its three end nodes instead of
/// extrapolating the degree-`G−1` polynomial. Everywhere the interpolant is held
/// to the bounds the log-concavity of the density puts on it
/// ([`ConcaveBounds`]). The prediction is exact for every Gaussian `α` no wider
/// than the stationary law (`ln r` is then quadratic), whatever its centre and
/// covariance relative to the grid.
///
/// Normalising the inner weights of target point `z'_j` gives `ŵ_{jl}`, the
/// quadrature rule of the law of `z` given `z'_j` and the data so far
/// ([`KernelRows`]). Nothing of size `|to| × |from|` is formed on a large grid: the
/// targets' rows are built, used and dropped a [`batch`] at a time.
pub(crate) struct ForwardKernel<'a, S> {
    gh: &'a GaussHermite,
    /// `ln r` on the points of `from`.
    log_ratio: Vec<S>,
    /// `κ` of [`ConcaveBounds`] per axis of `from`.
    curvature: Vec<S>,
    /// The factor `M` of the source's whitened law given a target.
    given: Vec<S>,
    /// `F M`: the factor of the source state given a target.
    state_factor: Vec<S>,
    /// The slopes of the standardised innovation in the inner variable, atoms by
    /// axes.
    innovation_slopes: Vec<S>,
    rules: Vec<&'a [f64]>,
    log_inner_weights: Vec<f64>,
    /// The explicit factor `f` of the source density.
    factor: FactorAround<S>,
    targets: Vec<Target<S>>,
}

/// What a kernel knows of one target point `z'` before any density is read.
struct Target<S> {
    /// The source's mean given `z'`, in standardised coordinates by axis.
    standardised: Vec<S>,
    /// The source state's mean given `z'`, by atom.
    state: Vec<S>,
    /// The mean given `z'` of the standardised innovation `u = (z' − φz)/√q`, by
    /// atom.
    innovation: Vec<S>,
    /// `ln N(z'; Φμ, T)`.
    log_gauss: S,
}

/// The laws of the source state given each of a batch of target points and the data so
/// far.
pub(crate) struct KernelRows<S> {
    /// The batch, as positions on the target grid.
    pub targets: Range<usize>,
    points: InnerPoints<S>,
    /// The normalised inner weights `ŵ_{jl}`, the target `j` fastest, then axis 0.
    pub weights: Vec<S>,
}

impl<S: Jet> KernelRows<S> {
    /// These rows of the conditional-expectation operator, the target fastest:
    /// `Σ_i M_{ji} f(z_i)` is `E[f(z) | z'_j]` for `f` carried by its values on the
    /// source grid.
    pub fn transfer(&self) -> Vec<S> {
        self.points.spread(&self.weights)
    }
}

/// The bounds a log-concave density puts on its interpolated log ratio, at one
/// inner point and for every line of one axis.
///
/// `ln h = ln(α/γ)` is concave (see the module docs). Along one axis, at `x`
/// between the nodes `x_i` and `x_{i+1}`, it lies on or above their chord and on
/// or below the lines through the two node pairs beside them; beyond an end node
/// it lies on or below the line through the end pair. Over the node gap past the end,
/// where the extrapolated polynomial still has a share
/// ([`GaussHermite::forward_basis`]), it is also kept from falling further under that
/// line than the next pair's line is above it, twice what a quadratic does. A line of
/// readings that falls without bound leaves the next axis nodal values that are not
/// concave, and an end pair among them may point upwards as steeply. The kernel interpolates
/// `ln r = ln h + ln(γ/e)`, and along axis `c` `ln(γ/e)` is a quadratic with
/// coefficient `κ = 1 − Σ_k F_{kc}²` in the standardised coordinate, so in terms
/// of `ln r` the line through a pair becomes the parabola
/// `line(x) + κ (x − x_i)(x − x_{i+1})`. A concave function restricted to a line is
/// concave, so the bounds hold at every stage of an axis-by-axis interpolation.
struct ConcaveBounds<'a, S> {
    nodes: &'a [f64],
    x: &'a S,
    curvature: &'a S,
    /// Through the pair around the point, or the end pair beyond the hull.
    chord: PairLine,
    /// Through the pairs on either side of it.
    beside: [Option<PairLine>; 2],
    place: Place,
}

/// Where an inner point is: between the end nodes, within one node gap past them, or
/// further out.
#[derive(Clone, Copy)]
enum Place {
    Inside,
    Passing,
    Beyond,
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

impl<'a, S: JetField> ConcaveBounds<'a, S> {
    /// The bounds at `x`; `None` on two nodes, where the interpolant is their line.
    fn at(nodes: &'a [f64], x: &'a S, curvature: &'a S) -> Option<Self> {
        let g = nodes.len();
        if g < 3 {
            return None;
        }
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
        let past = ((nodes[0] - at) / (nodes[1] - nodes[0])).max((at - nodes[g - 1]) / (nodes[g - 1] - nodes[g - 2]));
        let place = if past <= 0.0 { Place::Inside } else if past < 1.0 { Place::Passing } else { Place::Beyond };
        let beside = [i.checked_sub(1).map(line), (i + 2 < g).then(|| line(i + 1))];
        Some(Self { nodes, x, curvature, chord: line(i), beside, place })
    }

    /// The line through the pair at `pair`, as a bound on `ln r` at the point.
    fn line<'f>(&self, f: &impl Fn(usize) -> &'f S, pair: usize) -> S
    where
        S: 'f,
    {
        let left = add_real(self.x, -self.nodes[pair]);
        let right = add_real(self.x, -self.nodes[pair + 1]);
        let rise = f(pair + 1).sub(f(pair)).scale(1.0 / (self.nodes[pair + 1] - self.nodes[pair]));
        f(pair).add(&rise.mul(&left)).add(&self.curvature.mul(&left).mul(&right))
    }

    /// The interpolant's `reading` of the nodal values `f`, held to its bounds: itself
    /// up to `√ε` past a bound, and from there on bent towards the bound
    /// ([`hold_below`]) by a tenth of the room between the bounds at most. The reading
    /// keeps two continuous derivatives as a point meets a bound; cut off at the bound,
    /// it would leave a step in the slope of the marginal likelihood, as at the hull's
    /// edge ([`GaussHermite::forward_basis`]).
    ///
    /// The margin keeps the derivative channels of a resolved value. A function
    /// that is linear along the axis meets its bounds with equality, and there
    /// rounding alone would trade the interpolant's curvature for a line's. An
    /// atom of zero loading is such a function, and its curvature in the loading
    /// is what the rank decision reads. The margin is fixed because the rounding
    /// grows like `e^{x²/2}` towards the hull edge, where the bounds are needed.
    fn hold<'f>(&self, f: impl Fn(usize) -> &'f S, reading: S) -> S
    where
        S: 'f,
    {
        let margin = f64::EPSILON.sqrt();
        let over = reading.value() - self.chord.value(&f);
        let gaps = self.beside.iter().flatten().map(|line| line.value(&f) - self.chord.value(&f));
        let least = gaps.fold(f64::INFINITY, f64::min);
        let kept = match self.place {
            Place::Inside => over >= -margin && over <= least + margin,
            Place::Passing => over <= margin && over >= -least.max(0.0) - margin,
            Place::Beyond => over <= margin,
        };
        if kept {
            return reading;
        }
        let own = self.line(&f, self.chord.pair);
        let beside: Vec<S> = self.beside.iter().flatten().map(|line| self.line(&f, line.pair)).collect();
        // The room `1 / Σ 1/(line − chord)`, smooth where the nearer line changes, and
        // none where the nodal values are collinear or short of concave to rounding.
        let gaps: Vec<S> = beside.iter().map(|line| line.sub(&own)).collect();
        let room = if gaps.iter().all(|gap| gap.value() > margin) {
            recip(&gaps.iter().map(recip).reduce(|sum, term| sum.add(&term)).expect("three nodes have a pair beside any"))
        } else {
            own.constant_like(0.0)
        };
        let slack = add_real(&room.scale(0.1), margin);
        let (upper, lower) = match self.place {
            Place::Inside => (beside, Some(own)),
            Place::Passing => (vec![own.clone()], Some(own.sub(&room))),
            Place::Beyond => (vec![own], None),
        };
        let held = upper.iter().fold(reading, |held, line| hold_below(held, &add_real(line, margin), &slack));
        match lower {
            Some(lower) => hold_below(held.neg(), &add_real(&lower.neg(), margin), &slack).neg(),
            None => held,
        }
    }
}

/// `value` up to `limit`, and past it `limit + slack·tanh((value − limit)/slack)`,
/// which agrees with it there in value, slope and curvature.
fn hold_below<S: JetField>(value: S, limit: &S, slack: &S) -> S {
    let over = value.sub(limit);
    if over.value() <= 0.0 {
        return value;
    }
    let over = div(&over, slack);
    let h = over.value().tanh();
    let slope = 1.0 - h * h;
    let bent = over.compose_unary([
        h,
        slope,
        -2.0 * h * slope,
        slope * (6.0 * h * h - 2.0),
        h * slope * (16.0 - 24.0 * h * h),
    ]);
    limit.add(&slack.mul(&bent))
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
    /// `η` at every one of `states`.
    pub fn log_rates(&self, states: &States<'_, S>) -> impl Iterator<Item = S> + use<S> {
        states.along(&self.base, &self.loadings)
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

    /// This factor over the points `√2 F x` around any centre, with `x` over the
    /// product of `rules` and `F` the given `factor`.
    fn around(&self, factor: &[S], rules: &[&[f64]]) -> FactorAround<S> {
        let zero = self.constant.constant_like(0.0);
        let centre = vec![zero.clone(); rules.len()];
        let points = States { centre: &centre, factor, rules };
        let marks = self
            .marks
            .iter()
            .map(|mark| {
                let steps: Vec<S> = points.along(&zero, &mark.loadings).collect();
                let reach = steps.iter().fold(0.0, |reach: f64, step| reach.max(step.value().abs()));
                MarkAround { mark: mark.clone(), growth: steps.iter().map(exp).collect(), steps, reach }
            })
            .collect();
        FactorAround { marks, constant: self.constant.clone(), size: points.size() }
    }
}

/// A [`LogFactor`] on one set of points around a centre still to be given. Every
/// target of a kernel sees the same inner points around its own centre, so a
/// mark's log rate there is a number of the target plus a number of the point, and
/// its compensator one exponential per target times one per point.
pub(crate) struct FactorAround<S> {
    marks: Vec<MarkAround<S>>,
    constant: S,
    size: usize,
}

struct MarkAround<S> {
    mark: FactorMark<S>,
    /// The change of the log rate from the centre to every point.
    steps: Vec<S>,
    /// `e^step`.
    growth: Vec<S>,
    /// The largest `|step|`.
    reach: f64,
}

impl<S: JetField> FactorAround<S> {
    /// The factor at every point around each of `centres`, the centre fastest.
    fn at(&self, centres: &[impl AsRef<[S]>]) -> Vec<S> {
        /// Below this sum of magnitudes no factor of a compensator overflows or
        /// loses digits to underflow, whatever the signs.
        const SAFE_EXPONENT: f64 = 690.0;
        let mut out = vec![self.constant.clone(); self.size * centres.len()];
        for MarkAround { mark, steps, growth, reach } in &self.marks {
            let mut starts: Vec<S> = centres
                .iter()
                .map(|centre| {
                    let terms = mark.loadings.iter().zip(centre.as_ref());
                    terms.fold(mark.base.clone(), |sum, (a, z)| sum.add(&a.mul(z)))
                })
                .collect();
            if mark.count != 0.0 {
                for (values, step) in out.chunks_exact_mut(centres.len()).zip(steps) {
                    for (value, start) in values.iter_mut().zip(&starts) {
                        *value = value.add(&start.add(step).scale(mark.count));
                    }
                }
            }
            let Some(log_exposure) = mark.log_exposure else { continue };
            for start in &mut starts {
                *start = add_real(start, log_exposure);
            }
            let scales: Vec<Option<S>> = starts
                .iter()
                .map(|start| (start.value().abs() + reach < SAFE_EXPONENT).then(|| exp(start)))
                .collect();
            for ((values, step), growth) in out.chunks_exact_mut(centres.len()).zip(steps).zip(growth) {
                for ((value, start), scale) in values.iter_mut().zip(&starts).zip(&scales) {
                    *value = value.sub(&match scale {
                        Some(scale) => scale.mul(growth),
                        None => exp(&start.add(step)),
                    });
                }
            }
        }
        out
    }
}

/// The readings of the state at one node, as a function of it. Reading `r` is
/// `y = c + σ (a · z + ε)` with standard normal `ε`, so it adds
/// `−½ (residual_r − a_r · z)²` and a constant to the log-likelihood, with
/// `residual = (y − c)/σ`.
///
/// Together they are Gaussian in `z`. Every Gaussian law they meet is therefore
/// updated exactly ([`GivenReadings`]) before anything is integrated by a rule: a
/// precise reading leaves a law far narrower than the prediction, which no rule
/// spread like the prediction resolves.
#[derive(Clone, Debug)]
pub(crate) struct Readings<S> {
    pub residuals: Vec<S>,
    /// Readings by atoms.
    pub loadings: Vec<S>,
    /// The log of the product of the noise densities' peaks.
    pub constant: S,
}

impl<S: JetField> Readings<S> {
    /// `residual_r − a_r · z` at every one of `states`.
    pub fn remainders(&self, r: usize, states: &States<'_, S>) -> impl Iterator<Item = S> + use<S> {
        let atoms = states.centre.len();
        let against: Vec<S> = self.loadings[r * atoms..(r + 1) * atoms].iter().map(JetField::neg).collect();
        states.along(&self.residuals[r], &against)
    }

    /// The log-likelihood at every one of `states`.
    pub fn log_likelihood(&self, states: &States<'_, S>) -> Vec<S> {
        (0..self.residuals.len()).fold(vec![self.constant.clone(); states.size()], |mut sums, r| {
            for (sum, rest) in sums.iter_mut().zip(self.remainders(r, states)) {
                *sum = sum.sub(&square(&rest).scale(0.5));
            }
            sums
        })
    }
}

/// The law `N(m, F Fᵀ)` of a state given [`Readings`] of it, for any mean `m`. In
/// the whitened coordinates `y` of `z = m + F y` it is `N(shift, M Mᵀ)` with
/// `M Mᵀ = (I + BᵀB)⁻¹` and `B = A F`, which has no difference that a precise
/// reading could cancel.
struct GivenReadings<'a, S> {
    readings: &'a Readings<S>,
    /// `B`, readings by axes.
    slopes: Vec<S>,
    /// `M`, lower triangular.
    spread: Vec<S>,
    /// `ln det M` plus the readings' constant.
    peak: S,
}

impl<'a, S: JetField> GivenReadings<'a, S> {
    fn new(readings: &'a Readings<S>, factor: &[S], axes: usize) -> Self {
        let slopes = product(&readings.loadings, factor, axes);
        let zero = readings.constant.constant_like(0.0);
        let precision: Vec<S> = (0..axes * axes)
            .map(|at| {
                let (i, j) = (at / axes, at % axes);
                let own = zero.constant_like(if i == j { 1.0 } else { 0.0 });
                slopes.chunks_exact(axes).fold(own, |sum, b| sum.add(&b[i].mul(&b[j])))
            })
            .collect();
        let spread = precision_factor(&precision, axes);
        let peak = (0..axes).fold(readings.constant.clone(), |peak, c| peak.add(&ln(&spread[c * axes + c])));
        Self { readings, slopes, spread, peak }
    }

    /// `shift` for the mean `m`, and the log density of the readings under
    /// `N(m, F Fᵀ)`.
    fn at(&self, mean: &[S]) -> (Vec<S>, S) {
        let axes = mean.len();
        let zero = self.peak.constant_like(0.0);
        let mut pull = vec![zero.clone(); axes];
        let mut density = self.peak.clone();
        for (r, residual) in self.readings.residuals.iter().enumerate() {
            let a = &self.readings.loadings[r * axes..(r + 1) * axes];
            let rest = a.iter().zip(mean).fold(residual.clone(), |rest, (a, m)| rest.sub(&a.mul(m)));
            density = density.sub(&square(&rest).scale(0.5));
            for (pull, b) in pull.iter_mut().zip(&self.slopes[r * axes..(r + 1) * axes]) {
                *pull = pull.add(&b.mul(&rest));
            }
        }
        let half: Vec<S> = (0..axes)
            .map(|c| (c..axes).fold(zero.clone(), |sum, r| sum.add(&self.spread[r * axes + c].mul(&pull[r]))))
            .collect();
        let density = half.iter().fold(density, |density, h| density.add(&square(h).scale(0.5)));
        (product(&self.spread, &half, axes), density)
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

impl<'a, S: Jet> ForwardKernel<'a, S> {
    pub fn new(
        gh: &'a GaussHermite,
        from: &Grid<S>,
        density: &SplitDensity<S>,
        to: &Grid<S>,
        transitions: &[AtomTransition<S>],
    ) -> Self {
        let axes = from.dimension();
        let zero = density.smooth[0].constant_like(0.0);
        // ln r_i = s_i − ln e(z_i).
        let log_ratio = density.smooth.iter().zip(from.log_envelope()).map(|(s, e)| s.sub(&e)).collect();
        let curvature = (0..axes)
            .map(|c| {
                let spread = (0..axes).fold(zero.clone(), |sum, k| sum.add(&square(&from.factor[k * axes + c])));
                add_real(&spread.neg(), 1.0)
            })
            .collect();
        let SourceGivenTarget { gain, factor: given } = SourceGivenTarget::new(&from.factor, &from.atoms, transitions);
        let state_factor = product(&from.factor, &given, axes);
        // The standardised innovation is `u = √q (T⁻¹ d)` on average, with
        // `d = z' − Φμ`, and falls by `φ/√q` for every unit the source state
        // rises. Forming `z' − φz` as a difference would cancel to roundoff at
        // small `q` (a short gap or a slow atom), and dividing by `√q` would
        // amplify that roundoff without bound.
        let roots: Vec<S> = transitions.iter().map(innovation_root).collect();
        let innovation_slopes = (0..axes * axes)
            .map(|at| {
                let k = at / axes;
                if roots[k].value() == 0.0 {
                    return zero.clone();
                }
                div(&transitions[k].phi, &roots[k]).mul(&state_factor[at]).scale(-SQRT_2)
            })
            .collect();
        let covariance = product(&from.factor, &transposed(&from.factor, axes), axes);
        let root = covariance_factor(&predicted_covariance(&covariance, transitions), &from.atoms);
        let inverse = inverse_factor(&root, &from.atoms);
        let peak = from.atoms.iter().enumerate().fold(zero.clone(), |peak, (c, &k)| {
            add_real(&peak.sub(&ln(&root[k * axes + c])), -LOG_SQRT_TWO_PI)
        });
        let targets = (0..to.size())
            .map(|j| {
                let offset: Vec<S> = (0..axes)
                    .map(|k| to.coordinate(j, k).sub(&transitions[k].phi.mul(&from.centre[k])))
                    .collect();
                let whitened = product(&gain, &offset, axes);
                let residual = product(&inverse, &offset, axes);
                Target {
                    state: from
                        .centre
                        .iter()
                        .zip(product(&from.factor, &whitened, axes))
                        .map(|(centre, step)| centre.add(&step))
                        .collect(),
                    standardised: whitened.iter().map(|y| y.scale(FRAC_1_SQRT_2)).collect(),
                    innovation: (0..axes)
                        .map(|k| {
                            let solved = residual
                                .iter()
                                .enumerate()
                                .fold(zero.clone(), |sum, (c, r)| sum.add(&inverse[c * axes + k].mul(r)));
                            roots[k].mul(&solved)
                        })
                        .collect(),
                    log_gauss: residual.iter().fold(peak.clone(), |sum, r| sum.sub(&square(r).scale(0.5))),
                }
            })
            .collect();
        let (rules, log_inner_weights) = inner_rules(gh, &given, axes);
        let factor = density.factor.around(&state_factor, &rules);
        Self {
            gh,
            log_ratio,
            curvature,
            given,
            state_factor,
            innovation_slopes,
            rules,
            log_inner_weights,
            factor,
            targets,
        }
    }

    /// The targets in batches, each with its inner points, the log of every inner term
    /// there and the log of each target's sum of them. The target runs fastest.
    fn batches(&self) -> impl Iterator<Item = (Range<usize>, InnerPoints<S>, Vec<S>, Vec<S>)> {
        let size = batch(self.log_inner_weights.len());
        self.targets.chunks(size).enumerate().map(move |(at, targets)| {
            let standardised: Vec<&[S]> = targets.iter().map(|target| &target.standardised[..]).collect();
            let states: Vec<&[S]> = targets.iter().map(|target| &target.state[..]).collect();
            let points = InnerPoints::new(self.gh.order, &standardised, &self.given, &self.rules, |xs| {
                self.gh.forward_basis(xs, S::ORDER)
            });
            let mut terms = points.read(&self.gh.nodes, &self.log_ratio, Some(&self.curvature));
            let factors = self.factor.at(&states);
            for ((terms, factors), &weight) in
                terms.chunks_exact_mut(targets.len()).zip(factors.chunks_exact(targets.len())).zip(&self.log_inner_weights)
            {
                for (term, factor) in terms.iter_mut().zip(factors) {
                    *term = add_real(&term.add(factor), weight);
                }
            }
            let log_masses = log_sums_exp(&terms, targets.len());
            (at * size..at * size + targets.len(), points, terms, log_masses)
        })
    }

    /// The log predicted density at every point of the target grid.
    pub fn log_predicted(&self) -> Vec<S> {
        let log_masses = self.batches().flat_map(|(.., log_masses)| log_masses);
        log_masses.zip(&self.targets).map(|(log_mass, target)| log_mass.add(&target.log_gauss)).collect()
    }

    /// Every target point's row, a batch at a time, in the order of the target grid.
    pub fn rows(&self) -> impl Iterator<Item = KernelRows<S>> {
        self.batches().map(|(targets, points, mut weights, log_masses)| {
            for (at, weight) in weights.iter_mut().enumerate() {
                *weight = exp(&weight.sub(&log_masses[at % targets.len()]));
            }
            KernelRows { targets, points, weights }
        })
    }

    /// Atom `k`'s standardised innovation `u` and its source state `z` at every inner
    /// point of `targets`, the target fastest.
    pub fn innovations(&self, targets: &Range<usize>, k: usize) -> (Vec<S>, Vec<S>) {
        let axes = self.rules.len();
        let row = k * axes..(k + 1) * axes;
        let steps: Vec<S> = self.state_factor[row.clone()].iter().map(|f| f.scale(SQRT_2)).collect();
        let targets = &self.targets[targets.clone()];
        (
            affine(targets.iter().map(|t| t.innovation[k].clone()).collect(), &self.innovation_slopes[row], &self.rules),
            affine(targets.iter().map(|t| t.state[k].clone()).collect(), &steps, &self.rules),
        )
    }
}

/// The transition across one gap seen from its start: the inner points
/// `ζ = φz + √(2q) x` of a state `z`, read on the grid `to` at the gap's end.
///
/// The function read there is the logarithm of a smoother residual, carried by
/// the not-a-knot cubic spline through the nodes of `to`, linear beyond its hull.
///
/// Where the state is read at the gap's end, the inner points are those of its law
/// given the readings too, and every term carries their predictive density.
pub(crate) struct BackwardKernel<'a, S> {
    gh: &'a GaussHermite,
    to: &'a Grid<S>,
    transitions: &'a [AtomTransition<S>],
    rules: Vec<&'a [f64]>,
    log_inner_weights: Vec<f64>,
    /// `F⁻¹` of `to`.
    inverse: Vec<S>,
    /// `√q` on its atom's axis, atoms by axes: the factor of the state at the gap's
    /// end given its start.
    innovation_factor: Vec<S>,
    /// The readings at the gap's end, in the coordinates `innovation_factor` whitens.
    readings: Option<GivenReadings<'a, S>>,
    /// The factor of the inner points: `innovation_factor`, given the readings.
    state_factor: Vec<S>,
    /// `F⁻¹` times `state_factor`, lower triangular.
    standardised_factor: Vec<S>,
}

/// Where a state is at the end of a gap ([`BackwardKernel`]).
struct Arrival<S> {
    /// The mean at the gap's end, by atom.
    centre: Vec<S>,
    /// With readings there: the mean of the standardised innovation by axis, and
    /// the log density of the readings.
    read: Option<(Vec<S>, S)>,
}

impl<'a, S: Jet> BackwardKernel<'a, S> {
    pub fn new(
        gh: &'a GaussHermite,
        to: &'a Grid<S>,
        transitions: &'a [AtomTransition<S>],
        readings: Option<&'a Readings<S>>,
    ) -> Self {
        let axes = to.dimension();
        let inverse = inverse_factor(&to.factor, &to.atoms);
        let mut innovation_factor: Vec<S> = to.factor.iter().map(|f| f.constant_like(0.0)).collect();
        for (c, &k) in to.atoms.iter().enumerate() {
            innovation_factor[k * axes + c] = innovation_root(&transitions[k]);
        }
        let readings = readings.map(|readings| GivenReadings::new(readings, &innovation_factor, axes));
        let state_factor = match &readings {
            Some(law) => product(&innovation_factor, &law.spread, axes),
            None => innovation_factor.clone(),
        };
        let standardised_factor = product(&inverse, &state_factor, axes);
        let (rules, log_inner_weights) = inner_rules(gh, &standardised_factor, axes);
        Self {
            gh,
            to,
            transitions,
            rules,
            log_inner_weights,
            inverse,
            innovation_factor,
            readings,
            state_factor,
            standardised_factor,
        }
    }

    fn arrival(&self, start: &[S]) -> Arrival<S> {
        let centre: Vec<S> = self.transitions.iter().zip(start).map(|(transition, z)| transition.phi.mul(z)).collect();
        let Some(law) = &self.readings else { return Arrival { centre, read: None } };
        let (shift, density) = law.at(&centre);
        let steps = product(&self.innovation_factor, &shift, start.len());
        Arrival { centre: centre.iter().zip(&steps).map(|(z, step)| z.add(step)).collect(), read: Some((shift, density)) }
    }

    /// `values` on `to`, at every inner point around each of `centres`, the centre
    /// fastest.
    fn read_around(&self, centres: &[Vec<S>], values: &[S]) -> Vec<S> {
        let standardised: Vec<Vec<S>> = centres
            .iter()
            .map(|centre| {
                let offset: Vec<S> = centre.iter().zip(&self.to.centre).map(|(z, mu)| z.sub(mu)).collect();
                product(&self.inverse, &offset, self.rules.len()).iter().map(|y| y.scale(FRAC_1_SQRT_2)).collect()
            })
            .collect();
        InnerPoints::new(self.gh.order, &standardised, &self.standardised_factor, &self.rules, |xs| {
            self.gh.spline_basis(xs, S::ORDER)
        })
        .read(&self.gh.nodes, values, None)
    }

    /// `factor` on the inner points around any state's centre, for [`Self::terms`].
    pub fn around(&self, factor: &LogFactor<S>) -> FactorAround<S> {
        factor.around(&self.state_factor, &self.rules)
    }

    /// How many starts [`Self::terms`] takes at once.
    pub fn batch(&self) -> usize {
        batch(self.log_inner_weights.len())
    }

    /// The log of every inner term of `E[exp(factor + values) L | start]` for each of
    /// `starts`, the start fastest, with `L` the likelihood of the readings at the gap's
    /// end.
    pub fn terms(&self, starts: &[Vec<S>], factor: &FactorAround<S>, values: &[S]) -> Vec<S> {
        let (centres, reads): (Vec<Vec<S>>, Vec<_>) = starts
            .iter()
            .map(|start| {
                let Arrival { centre, read } = self.arrival(start);
                (centre, read)
            })
            .unzip();
        let mut terms = factor.at(&centres);
        let values = self.read_around(&centres, values);
        for ((terms, values), &weight) in
            terms.chunks_exact_mut(starts.len()).zip(values.chunks_exact(starts.len())).zip(&self.log_inner_weights)
        {
            for ((term, value), read) in terms.iter_mut().zip(values).zip(&reads) {
                *term = add_real(&term.add(value), weight);
                if let Some((_, density)) = read {
                    *term = term.add(density);
                }
            }
        }
        terms
    }

    /// The standardised innovation `u` of every atom at every inner point of the
    /// state `start`, where readings at the gap's end make it depend on the start.
    /// `None` without them: [`Self::innovation_power`] then serves every start.
    pub fn innovations(&self, start: &[S]) -> Option<Vec<Vec<S>>> {
        let law = self.readings.as_ref()?;
        let (shift, _) = self.arrival(start).read?;
        let axes = start.len();
        let mut by_atom = vec![Vec::new(); axes];
        for (c, &k) in self.to.atoms.iter().enumerate() {
            let slopes: Vec<S> = law.spread[c * axes..(c + 1) * axes].iter().map(|m| m.scale(SQRT_2)).collect();
            by_atom[k] = affine(vec![shift[c].clone()], &slopes, &self.rules);
        }
        Some(by_atom)
    }

    /// `Π_k u_k^{powers[k]}` of the standardised innovations at every inner point of
    /// any state, without readings at the gap's end.
    pub fn innovation_power(&self, powers: &[u8]) -> Vec<f64> {
        self.rules.iter().zip(&self.to.atoms).fold(vec![1.0], |products, (rule, &k)| {
            rule.iter()
                .flat_map(|x| {
                    let factor = (SQRT_2 * x).powi(i32::from(powers[k]));
                    products.iter().map(move |product| product * factor)
                })
                .collect()
        })
    }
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
    log_sum_exp_of(terms, 1)
}

/// [`log_sum_exp`] of each of `sums` sums whose terms take turns in `terms`.
pub(crate) fn log_sums_exp<S: JetField>(terms: &[S], sums: usize) -> Vec<S> {
    (0..sums).map(|first| log_sum_exp_of(&terms[first..], sums)).collect()
}

/// [`log_sum_exp`] of every `step`-th term.
fn log_sum_exp_of<S: JetField>(terms: &[S], step: usize) -> S {
    let shift = terms
        .iter()
        .step_by(step)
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
        .step_by(step)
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
