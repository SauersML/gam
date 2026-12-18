//! A flexible row's fourth derivatives against one fixed matrix.
//!
//! The outer Hessian reads of a row `tr(S·(∇⁴f[x, y] + ∇³f[v]))` in its coordinates ζ, for many
//! pairs of directions and one `S`. That is the `ε₁ε₂` coefficient of `tr(S·∇²f)` at
//! `ζ + ε₁x + ε₂y + ε₁ε₂v`. The row is a sum of functions `f(g)` of few indices `g`, and
//! `tr(S·∇²f(g)) = f''(g)·∇gᵀS∇g + f'(g)·tr(S·∇²g)`, so no Hessian is formed: at a node `∇η` and
//! `∇χ` are combinations of the intercept's gradient, the slope's axis and the basis values there,
//! and only the products of those few vectors with `S` enter. [`Pairs`] carries several pairs of
//! directions at once.

use super::*;

/// How many pairs of directions one [`Pairs`] carries.
pub(crate) const LANES: usize = 8;

/// `value + ε₁·x + ε₂·y + ε₁ε₂·xy` with `ε₁² = ε₂² = 0`, for every lane's pair of directions.
#[derive(Clone, Copy)]
pub(crate) struct Pairs {
    value: f64,
    x: [f64; LANES],
    y: [f64; LANES],
    xy: [f64; LANES],
}

impl Pairs {
    pub(crate) const ZERO: Self = Self::constant(0.0);

    pub(crate) const fn constant(value: f64) -> Self {
        Self { value, x: [0.0; LANES], y: [0.0; LANES], xy: [0.0; LANES] }
    }

    /// Sets the motion of one lane.
    pub(crate) fn set_lane(&mut self, lane: usize, [x, y, xy]: [f64; 3]) {
        (self.x[lane], self.y[lane], self.xy[lane]) = (x, y, xy);
    }

    #[inline(always)]
    pub(crate) fn scale(self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            x: self.x.map(|part| part * factor),
            y: self.y.map(|part| part * factor),
            xy: self.xy.map(|part| part * factor),
        }
    }

    /// `f(self)` from the first derivatives of `f` at the value, `stack[k] = f⁽ᵏ⁾`.
    fn compose(self, stack: &[f64]) -> Self {
        let mut out = self.scale(stack[1]);
        out.value = stack[0];
        for lane in 0..LANES {
            out.xy[lane] += stack[2] * self.x[lane] * self.y[lane];
        }
        out
    }

    /// `[1, δ, δ²/2]` of the motion `δ` from the value.
    pub(crate) fn powers(self) -> [Self; 3] {
        let motion = Self { value: 0.0, ..self };
        [Self::constant(1.0), motion, (motion * motion).scale(0.5)]
    }
}

impl Add for Pairs {
    type Output = Self;
    #[inline(always)]
    fn add(mut self, other: Self) -> Self {
        self.value += other.value;
        for lane in 0..LANES {
            self.x[lane] += other.x[lane];
            self.y[lane] += other.y[lane];
            self.xy[lane] += other.xy[lane];
        }
        self
    }
}

impl Sub for Pairs {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self + other.scale(-1.0)
    }
}

impl Mul for Pairs {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        let mut out = Self::constant(self.value * other.value);
        for lane in 0..LANES {
            out.x[lane] = self.value * other.x[lane] + self.x[lane] * other.value;
            out.y[lane] = self.value * other.y[lane] + self.y[lane] * other.value;
            out.xy[lane] = self.value * other.xy[lane]
                + self.xy[lane] * other.value
                + self.x[lane] * other.y[lane]
                + self.y[lane] * other.x[lane];
        }
        out
    }
}

/// `Σ_k row[k]·powers[k]`.
fn taylor(row: &[f64], powers: &[Pairs; 3]) -> Pairs {
    Pairs::constant(row[0]) + powers[1].scale(row[1]) + powers[2].scale(row[2])
}

/// `S·v`.
fn image(weight: &Array2<f64>, vector: &[Pairs]) -> Vec<Pairs> {
    let row = |row: ArrayView1<'_, f64>| {
        row.iter().zip(vector).fold(Pairs::ZERO, |sum, (&s, &value)| sum + value.scale(s))
    };
    weight.rows().into_iter().map(row).collect()
}

fn dot(left: &[Pairs], right: &[Pairs]) -> Pairs {
    left.iter().zip(right).fold(Pairs::ZERO, |sum, (&a, &b)| sum + a * b)
}

/// A function `g` of ζ along the pairs.
struct Traced {
    value: Pairs,
    /// `∇gᵀS∇g`.
    square: Pairs,
    /// `tr(S·∇²g)`.
    trace: Pairs,
}

impl Traced {
    /// `tr(S·∇²f(g))`, with `f`'s derivatives at the value of `g`.
    fn composed(&self, stack: &[f64; 6]) -> Pairs {
        self.value.compose(&stack[2..]) * self.square + self.value.compose(&stack[1..]) * self.trace
    }
}

/// `q₀`, `q₁` or `q̇₁` along the pairs, with its gradient's entries.
pub(crate) struct TracedMarginal {
    gradient: Vec<(usize, Pairs)>,
    traced: Traced,
}

impl TracedMarginal {
    pub(crate) fn new(
        weight: &Array2<f64>,
        value: Pairs,
        gradient: Vec<(usize, Pairs)>,
        trace: Pairs,
    ) -> Self {
        let mut square = Pairs::ZERO;
        for &(i, left) in &gradient {
            let against = |sum: Pairs, &(j, right): &(usize, Pairs)| sum + right.scale(weight[[i, j]]);
            square = square + left * gradient.iter().fold(Pairs::ZERO, against);
        }
        Self { gradient, traced: Traced { value, square, trace } }
    }
}

/// The matrix and the motion of ζ. The warp's and then the deviation's coefficients follow the
/// slope's coordinate.
pub(crate) struct TraceFrame<'m> {
    pub(crate) weight: &'m Array2<f64>,
    pub(crate) moved: &'m [Pairs],
    pub(crate) slope: usize,
}

/// `h(z)` and the derivatives of `w` at the argument the node was laid at, along the coefficients.
struct Held {
    warp: Pairs,
    link: [Pairs; TERMS],
}

/// The index at one node along the pairs.
struct TracedNode {
    /// The powers of the motion of `u`.
    powers: [Pairs; 3],
    warp: Pairs,
    eta: Pairs,
    chi: Pairs,
    /// `s·w''(u)` and `s·w'''(u)`.
    bend: Pairs,
    twist: Pairs,
}

/// The intercept along the pairs: `∇a`, `S∇a` and `∇aᵀS∇a`.
struct Root {
    gradient: Vec<Pairs>,
    image: Vec<Pairs>,
    norm: Pairs,
}

/// The derivatives of `η` and `χ` at one node against `S`. Both traces leave out what
/// `T = tr(S·∇²a)` adds: `χ·T` to that of `η`, `s·w''·T` to that of `χ`.
struct NodeTrace {
    eta_square: Pairs,
    eta_trace: Pairs,
    chi_square: Pairs,
    chi_trace: Pairs,
    /// `∇χᵀS∇η`.
    cross: Pairs,
}

impl Nodes {
    fn held(&self, frame: &TraceFrame<'_>) -> Vec<Held> {
        let (warps, links) = frame.moved[frame.slope + 1..].split_at(self.warps);
        let held = |(n, node): (usize, &Node)| {
            let mut held =
                Held { warp: Pairs::constant(node.warp), link: node.link.map(Pairs::constant) };
            for (&moved, &value) in warps.iter().zip(self.warp_basis(n)) {
                held.warp = held.warp + moved.scale(value);
            }
            for (&moved, stack) in links.iter().zip(self.link_basis(n)) {
                for (sum, &value) in held.link.iter_mut().zip(stack) {
                    *sum = *sum + moved.scale(value);
                }
            }
            held
        };
        self.nodes.iter().enumerate().map(held).collect()
    }

    fn traced(&self, n: usize, held: &Held, a: Pairs, b: Pairs) -> TracedNode {
        let s = self.scale;
        let u = a + b.scale(self.nodes[n].z);
        let powers = u.powers();
        let link = |m: usize| {
            let [held, first, second] = [0, 1, 2].map(|k| held.link[m + k]);
            (held + first * powers[1] + second * powers[2]).scale(s)
        };
        TracedNode {
            powers,
            warp: held.warp,
            eta: (u + b * held.warp).scale(s) + link(0),
            chi: Pairs::constant(s) + link(1),
            bend: link(2),
            twist: link(3),
        }
    }

    /// Adds `slope·e_b + warp·H + Σ_m link[m]·W⁽ᵐ⁾` of node `n` to `out`.
    fn spread(
        &self,
        n: usize,
        axis: usize,
        [slope, warp]: [Pairs; 2],
        link: &[Pairs],
        out: &mut [Pairs],
    ) {
        out[axis] = out[axis] + slope;
        let (warps, links) = out[axis + 1..].split_at_mut(self.warps);
        for (slot, &value) in warps.iter_mut().zip(self.warp_basis(n)) {
            if value != 0.0 {
                *slot = *slot + warp.scale(value);
            }
        }
        for (slot, stack) in links.iter_mut().zip(self.link_basis(n)) {
            if stack.iter().any(|&value| value != 0.0) {
                for (&coefficient, &value) in link.iter().zip(stack) {
                    *slot = *slot + coefficient.scale(value);
                }
            }
        }
    }

    /// With `û = ∇u = ∇a + z·e_b`, `k = s·(h·e_b + b·H + W)` and `c = s·W'`, the gradients are
    /// `∇η = χ·û + k` and `∇χ = s·w''·û + c`. `W⁽ᵐ⁾` at the moved argument is its Taylor sum in
    /// the basis derivatives at the held one.
    fn against(
        &self,
        n: usize,
        node: &TracedNode,
        b: Pairs,
        root: &Root,
        frame: &TraceFrame<'_>,
    ) -> NodeTrace {
        let (s, z, axis, weight) = (self.scale, self.nodes[n].z, frame.slope, frame.weight);
        let (warps, links) = (self.warp_basis(n), self.link_basis(n));
        let (first_warp, first_link) = (axis + 1, axis + 1 + warps.len());

        // The products of `e_b`, `H` and `W⁽ᵐ⁾` with `S` and with `S∇a`.
        let (mut slope_warp, mut warp_warp) = (0.0, 0.0);
        let (mut slope_link, mut warp_link, mut link_link) = ([0.0; 5], [0.0; 4], [[0.0; 4]; 4]);
        let (mut root_warp, mut root_link) = (Pairs::ZERO, [Pairs::ZERO; 5]);
        for (i, &left) in warps.iter().enumerate().filter(|(_, value)| **value != 0.0) {
            let row = weight.row(first_warp + i);
            root_warp = root_warp + root.image[first_warp + i].scale(left);
            slope_warp += left * row[axis];
            for (j, &right) in warps.iter().enumerate() {
                warp_warp += left * row[first_warp + j] * right;
            }
            for (j, stack) in links.iter().enumerate() {
                for (sum, &right) in warp_link.iter_mut().zip(stack) {
                    *sum += left * row[first_link + j] * right;
                }
            }
        }
        for (i, stack) in links.iter().enumerate() {
            if stack.iter().all(|&value| value == 0.0) {
                continue;
            }
            let row = weight.row(first_link + i);
            for (m, &left) in stack[..5].iter().enumerate() {
                slope_link[m] += left * row[axis];
                root_link[m] = root_link[m] + root.image[first_link + i].scale(left);
            }
            let mut against = [0.0; 4];
            for (j, other) in links.iter().enumerate() {
                for (sum, &right) in against.iter_mut().zip(other) {
                    *sum += row[first_link + j] * right;
                }
            }
            for (sums, &left) in link_link.iter_mut().zip(stack) {
                for (sum, &right) in sums.iter_mut().zip(&against) {
                    *sum += left * right;
                }
            }
        }

        let slope_slope = weight[[axis, axis]];
        let powers = &node.powers;
        let link_link = |i: usize, j: usize| {
            let l = &link_link;
            let second = l[i + 2][j] + 2.0 * l[i + 1][j + 1] + l[i][j + 2];
            taylor(&[l[i][j], l[i + 1][j] + l[i][j + 1], second], powers)
        };
        let u_slope = root.image[axis] + Pairs::constant(z * slope_slope);
        let u_warp = root_warp + Pairs::constant(z * slope_warp);
        let u_link = |m: usize| {
            let along = root_link[m] + root_link[m + 1] * powers[1] + root_link[m + 2] * powers[2];
            along + taylor(&slope_link[m..], powers).scale(z)
        };
        let &TracedNode { warp: h, chi, bend, twist, .. } = node;
        let uu = root.norm + root.image[axis].scale(2.0 * z) + Pairs::constant(z * z * slope_slope);
        let uk = (h * u_slope + b * u_warp + u_link(0)).scale(s);
        let uc = u_link(1).scale(s);
        let along_slope = h.scale(slope_slope)
            + b.scale(2.0 * slope_warp)
            + taylor(&slope_link, powers).scale(2.0);
        let along_warp = b.scale(warp_warp) + taylor(&warp_link, powers).scale(2.0);
        let kk = (h * along_slope + b * along_warp + link_link(0, 0)).scale(s * s);
        let kc = h * taylor(&slope_link[1..], powers)
            + b * taylor(&warp_link[1..], powers)
            + link_link(0, 1);
        NodeTrace {
            eta_square: chi * (chi * uu + uk.scale(2.0)) + kk,
            eta_trace: bend * uu + uc.scale(2.0) + Pairs::constant(2.0 * s * slope_warp),
            chi_square: bend * (bend * uu + uc.scale(2.0)) + link_link(1, 1).scale(s * s),
            chi_trace: twist * uu + u_link(2).scale(2.0 * s),
            cross: bend * (chi * uu + uk) + chi * uc + kc.scale(s * s),
        }
    }
}

impl Timepoint {
    /// `η`, `χ` and, where the row reads it, `∂F/∂a` over the target, with `q` the timepoint's
    /// marginal index.
    fn traced(&self, frame: &TraceFrame<'_>, q: &TracedMarginal) -> (Traced, Traced, Option<Traced>) {
        let (nodes, s, axis) = (&self.calibration, self.calibration.scale, frame.slope);
        let b = Pairs::constant(self.b) + frame.moved[axis];
        let stack = hermite(self.q);
        let index = &q.traced;
        let target_density = index.value.compose(&stack).scale(self.target_density);
        let target = index.value.compose(&[0.0, stack[0], stack[1]]).scale(self.target_density);

        // Each step settles the intercept to one order more.
        let held = nodes.held(frame);
        let mut a = Pairs::constant(self.a);
        for _ in 0..2 {
            let mut gap = target.scale(-1.0);
            for (n, held) in held.iter().enumerate() {
                let node = &nodes.nodes[n];
                let [d1, d2, ..] = hermite(node.eta);
                let mass = nodes.traced(n, held, a, b).eta.compose(&[0.0, d1, d2]);
                gap = gap + mass.scale(node.density);
            }
            a = a - gap.scale(1.0 / self.slope);
        }

        // `∂F/∂a` and `∇F` at a held intercept, which give the intercept's gradient.
        let mut slope = Pairs::ZERO;
        let mut pull = vec![Pairs::ZERO; frame.moved.len()];
        let mut along = Vec::with_capacity(held.len());
        for (n, held) in held.iter().enumerate() {
            let laid = &nodes.nodes[n];
            let node = nodes.traced(n, held, a, b);
            let density = node.eta.compose(&hermite(laid.eta)).scale(laid.density);
            let steep = density.scale(s);
            slope = slope + density * node.chi;
            let entries = [density * (node.chi.scale(laid.z) + node.warp.scale(s)), steep * b];
            nodes.spread(n, axis, entries, &node.powers.map(|power| steep * power), &mut pull);
            along.push((node, density));
        }
        let i = 1.0 / slope.value;
        let inverse = slope.compose(&[i, -i * i, 2.0 * i * i * i]);
        for &(zeta, value) in &q.gradient {
            pull[zeta] = pull[zeta] - target_density * value;
        }
        let gradient: Vec<Pairs> = pull.iter().map(|&pull| (pull * inverse).scale(-1.0)).collect();
        let image_of_root = image(frame.weight, &gradient);
        let root = Root { norm: dot(&gradient, &image_of_root), gradient, image: image_of_root };

        // The second derivatives of `F` and the first two of `∂F/∂a`, whose parts along `∇a` and
        // `∇²a` both have the coefficient `∂²F/∂a²`.
        let (mut curvature, mut mass, mut trace) = (Pairs::ZERO, Pairs::ZERO, Pairs::ZERO);
        let mut lean = vec![Pairs::ZERO; frame.moved.len()];
        for (n, (node, density)) in along.iter().enumerate() {
            let (z, density) = (nodes.nodes[n].z, *density);
            let at = nodes.against(n, node, b, &root, frame);
            let turn = density * node.eta * node.chi;
            let bend = density * node.bend - turn * node.chi;
            curvature = curvature + bend;
            mass = mass + density * (at.eta_trace - node.eta * at.eta_square);
            if self.with_density {
                let square = turn * node.eta - density * node.chi;
                trace = trace + density * (at.chi_trace - (node.eta * at.cross).scale(2.0))
                    - turn * at.eta_trace
                    + square * at.eta_square;
                let [_, step, half] = node.powers;
                let (steep, turn) = (density.scale(s), turn.scale(-s));
                let entries = [bend.scale(z) + turn * node.warp, turn * b];
                let link = [turn, steep + turn * step, steep * step + turn * half, steep * half];
                nodes.spread(n, axis, entries, &link, &mut lean);
            }
        }
        let bent = target_density * (index.trace - index.value * index.square) - mass;
        let bent = bent * inverse;
        let density = self.with_density.then(|| {
            for (slot, &root) in lean.iter_mut().zip(&root.gradient) {
                *slot = *slot + curvature * root;
            }
            Traced {
                value: slope,
                square: dot(&lean, &image(frame.weight, &lean)),
                trace: trace + curvature * bent,
            }
        });

        let node = self.observed.traced(0, &self.observed.held(frame)[0], a, b);
        let at = self.observed.against(0, &node, b, &root, frame);
        let eta = Traced {
            value: node.eta,
            square: at.eta_square,
            trace: at.eta_trace + node.chi * bent,
        };
        let chi = Traced {
            value: node.chi,
            square: at.chi_square,
            trace: at.chi_trace + node.bend * bent,
        };
        (eta, chi, density)
    }
}

impl FlexRow {
    /// `tr(S·(∇⁴_ζ(ℓ∘G)[x, y] + ∇³_ζ(ℓ∘G)[v]))` for every lane's motion `(x, y, v)` of ζ, with the
    /// marginal indices `[q₀, q₁, q̇₁]` along it.
    pub(crate) fn traces(&self, frame: &TraceFrame<'_>, q: &[TracedMarginal; 3]) -> [f64; LANES] {
        let [entry_stack, exit_stack, chi_stack, density_stack, rate_stack] = &self.stacks;
        let mut sum = Pairs::ZERO;
        if let Some(entry) = &self.entry {
            sum = sum + entry.traced(frame, &q[0]).0.composed(entry_stack);
        }
        let (eta, chi, density) = self.exit.traced(frame, &q[1]);
        sum = sum + eta.composed(exit_stack);
        if let Some(density) = density {
            sum = sum
                + chi.composed(chi_stack)
                + density.composed(density_stack)
                + q[1].traced.composed(&self.marginal_stack())
                + q[2].traced.composed(rate_stack);
        }
        sum.xy
    }
}
