//! A flexible survival row and its derivatives in its primaries.
//!
//! With the observed indices `η₀`, `η₁` at entry and exit, `χ₁ = ∂η₁/∂a` and the density
//! normalization `D₁ = ∂F/∂a` of the exit calibration, the negative log-likelihood is
//! ```text
//! ℓ = w₀·logΦ(−η₀) − w·(1−d)·logΦ(−η₁) + w·d·[½η₁² + ½q₁² − ln χ₁ + ln D₁ − ln q̇₁ + ln 2π] .
//! ```
//! At each timepoint `F(a, x) = E[Φ(η(Z))] = Φ(q)` defines the intercept `a` as a function of the
//! marginal index `q` and `x = (b, β_h, β_w)`, the slope and the deviations' coefficients.
//!
//! **One sum.** `F` is a sum over nodes ([`FlexIndex`]), and every derivative differentiates its
//! terms with the nodes held still. A link cell's edge `z = (τ − a)/b` moves, but the polynomials of
//! the link deviation on its two sides differ by `J·(u − τ)⁵/120`, `J` the jump of `w⁽⁵⁾`. The mass
//! between a held edge and the moved one is then of order six in the motion, and that of `∂F/∂a` has
//! one term of order five ([`Kink`]). Through order five the derivatives are those of the integral.
//!
//! **Along directions.** Order three and higher are only ever contracted with directions, so the
//! row's value, gradient and Hessian are evaluated over numbers with one `ε`, `ε² = 0`, for each
//! direction ([`Along`]): the coefficient of their product is the contraction. At a node the index
//! depends on `(a, x)` through a gradient and a Hessian that only the intercept, the slope and one
//! line of basis values enter, so a contraction costs one symmetric update per node. Contractions
//! that differ in their last direction only share that pass ([`Fan`]).

use super::*;
use crate::bms::flex_index;
use smallvec::SmallVec;
use std::ops::{Add, Mul, Sub};

pub(crate) mod scores;
pub(crate) mod trace;

/// A row's Hessian integrates `φ(z)·φ(η)` times a polynomial in `z` of at most this degree:
/// `(η² − 1)·χ·∇η·∇ηᵀ` of the density normalization, where `η` has degree five and `χ` four.
const NODE_DEGREE: usize = 24;

/// The least degree of a link deviation whose fourth derivative is continuous. With a lower one, the
/// mass that a moving edge passes would enter the row's higher derivatives.
pub(crate) const LINK_DEGREE: usize = 5;

/// The coefficients of a deviation's polynomial, whose degree is [`LINK_DEGREE`] at most.
pub(crate) const TERMS: usize = LINK_DEGREE + 1;

type FlexIndex<'a> = flex_index::FlexIndex<'a, TERMS>;
type Piece<'a> = flex_index::Piece<'a, TERMS>;

/// How many directions, or pairs of them, one pass over a row's nodes carries.
pub(crate) const LANES: usize = 8;

/// A row's motion along the directions of a pass: two shared ones and the lanes at most.
type Motion = SmallVec<[f64; LANES + 2]>;

/// A number along the directions of a contraction: `f64` without one, [`Fan`] along each of
/// several, [`Dual`] along one more than the number it is made of.
trait Along: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    /// The order of a contraction.
    const DIRECTIONS: usize;
    /// How many contractions it carries, which differ in their last direction.
    const WIDTH: usize;
    /// `value + Σ_i ε_i·motion_i`. A direction past the end of `motion` leaves the number at rest.
    fn moving(value: f64, motion: &[f64]) -> Self;
    fn scale(self, factor: f64) -> Self;
    fn value(self) -> f64;
    /// The derivative along every direction at once, for the last direction `lane`.
    fn contraction(self, lane: usize) -> f64;

    fn constant(value: f64) -> Self {
        Self::moving(value, &[0.0; 3][..Self::DIRECTIONS])
    }

    /// `f(self)` from the derivatives of `f` at the value, `stack[k] = f⁽ᵏ⁾`.
    fn compose(self, stack: &[f64]) -> Self {
        let motion = self - Self::constant(self.value());
        let mut power = Self::constant(1.0);
        let mut sum = Self::constant(stack[0]);
        for k in 1..=Self::DIRECTIONS {
            power = (power * motion).scale(1.0 / k as f64);
            sum = sum + power.scale(stack[k]);
        }
        sum
    }
}

impl Along for f64 {
    const DIRECTIONS: usize = 0;
    const WIDTH: usize = 1;
    fn moving(value: f64, _: &[f64]) -> Self {
        value
    }
    fn scale(self, factor: f64) -> Self {
        self * factor
    }
    fn value(self) -> f64 {
        self
    }
    fn contraction(self, _: usize) -> f64 {
        self
    }
}

/// `x + Σ_l ε_l·y_l` with `ε_l·ε_m = 0` for all `l` and `m`: a number along each of [`LANES`]
/// directions by itself.
#[derive(Clone, Copy)]
struct Fan(f64, [f64; LANES]);

impl Add for Fan {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0, std::array::from_fn(|lane| self.1[lane] + other.1[lane]))
    }
}

impl Sub for Fan {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0, std::array::from_fn(|lane| self.1[lane] - other.1[lane]))
    }
}

impl Mul for Fan {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        let lane = |lane: usize| self.0 * other.1[lane] + self.1[lane] * other.0;
        Self(self.0 * other.0, std::array::from_fn(lane))
    }
}

impl Along for Fan {
    const DIRECTIONS: usize = 1;
    const WIDTH: usize = LANES;
    #[inline(always)]
    fn moving(value: f64, motion: &[f64]) -> Self {
        let mut lanes = [0.0; LANES];
        for (lane, &motion) in lanes.iter_mut().zip(motion) {
            *lane = motion;
        }
        Self(value, lanes)
    }
    #[inline(always)]
    fn scale(self, factor: f64) -> Self {
        Self(self.0 * factor, self.1.map(|motion| motion * factor))
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self.0
    }
    #[inline(always)]
    fn contraction(self, lane: usize) -> f64 {
        self.1[lane]
    }
}

/// `x + ε·y` with `ε² = 0`, over numbers along one direction fewer.
#[derive(Clone, Copy)]
struct Dual<T>(T, T);

impl<T: Along> Add for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0, self.1 + other.1)
    }
}

impl<T: Along> Sub for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0, self.1 - other.1)
    }
}

impl<T: Along> Mul for Dual<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0, self.0 * other.1 + self.1 * other.0)
    }
}

impl<T: Along> Along for Dual<T> {
    const DIRECTIONS: usize = T::DIRECTIONS + 1;
    const WIDTH: usize = T::WIDTH;
    #[inline(always)]
    fn moving(value: f64, motion: &[f64]) -> Self {
        Self(T::moving(value, &motion[1..]), T::constant(motion[0]))
    }
    #[inline(always)]
    fn scale(self, factor: f64) -> Self {
        Self(self.0.scale(factor), self.1.scale(factor))
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self.0.value()
    }
    #[inline(always)]
    fn contraction(self, lane: usize) -> f64 {
        self.1.contraction(lane)
    }
}

/// `φ⁽ᵏ⁾(x)/φ(x)`.
fn hermite(x: f64) -> [f64; 4] {
    [1.0, -x, x * x - 1.0, x * (3.0 - x * x)]
}

/// The derivatives of `ln x`.
fn ln_stack(x: f64) -> [f64; 6] {
    let i = 1.0 / x;
    let i2 = i * i;
    [x.ln(), i, -i2, 2.0 * i2 * i, -6.0 * i2 * i2, 24.0 * i2 * i2 * i]
}

/// The derivatives of `logΦ(−η)`.
fn survival_stack(eta: f64) -> Result<[f64; 6], String> {
    if eta != f64::NEG_INFINITY && !eta.is_finite() {
        return Err(format!("the flexible row's index is not finite: {eta}"));
    }
    let [d0, d1, d2, d3, d4, d5] =
        gam_math::probability::normal_logcdf_derivatives_through_fifth(-eta);
    Ok([d0, -d1, d2, -d3, d4, -d5])
}

/// A function's value, gradient and Hessian, of which the lower triangle is kept row by row.
struct Jet<T> {
    value: T,
    gradient: Vec<T>,
    hessian: Vec<T>,
}

/// The place of `(i, j)`, `i ≥ j`, in a lower triangle.
const fn at(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

impl<T: Along> Jet<T> {
    fn zero(variables: usize) -> Self {
        let zero = T::constant(0.0);
        Self {
            value: zero,
            gradient: vec![zero; variables],
            hessian: vec![zero; at(variables, 0)],
        }
    }

    #[inline(always)]
    fn add(&mut self, i: usize, j: usize, term: T) {
        let slot = &mut self.hessian[at(i, j)];
        *slot = *slot + term;
    }

    /// Adds `weight` times the Hessian that `u = a + b·z` bends: `entries[0]` is the coefficient
    /// of `∇u∇uᵀ`, and an entry `(t, c)` from the third on that of `∇u e_tᵀ + e_t∇uᵀ`.
    fn add_bend(&mut self, weight: T, z: f64, entries: &[(usize, T)]) {
        let block = weight * entries[0].1;
        self.add(0, 0, block);
        self.add(1, 0, block.scale(z));
        self.add(1, 1, block.scale(z * z));
        for &(t, coefficient) in &entries[2..] {
            let term = weight * coefficient;
            self.add(t, 0, term);
            self.add(t, 1, term.scale(z));
        }
    }

    /// Adds `f(g)` of the function `g`, with `f`'s derivatives at the value of `g`.
    fn add_composed(&mut self, g: &Self, stack: &[f64; 6]) {
        let [f0, f1, f2] = [0, 1, 2].map(|k| g.value.compose(&stack[k..]));
        self.value = self.value + f0;
        for (i, &left) in g.gradient.iter().enumerate() {
            self.gradient[i] = self.gradient[i] + f1 * left;
            let left = f2 * left;
            for (j, &right) in g.gradient[..=i].iter().enumerate() {
                self.add(i, j, left * right + f1 * g.hessian[at(i, j)]);
            }
        }
    }

    /// `[∂_i∂_j + r_i·∂_a∂_j + r_j·∂_a∂_i + r_i·r_j·∂_a²]f` in the primaries `i ≥ j`, `r` the
    /// intercept's gradient: the Hessian of `f(a(x), x)` without `∂_a f` times that of `a`.
    fn chained(&self, r: &[T], slope_axis: usize, i: usize, j: usize) -> T {
        let variable = |axis: usize| (axis >= slope_axis).then(|| axis - slope_axis + 1);
        let mut sum = self.hessian[0] * r[i] * r[j];
        if let Some(t) = variable(i) {
            sum = sum + self.hessian[at(t, 0)] * r[j];
        }
        if let Some(t) = variable(j) {
            sum = sum + self.hessian[at(t, 0)] * r[i];
        }
        if let (Some(t), Some(v)) = (variable(i), variable(j)) {
            sum = sum + self.hessian[at(t, v)];
        }
        sum
    }

    /// `f(a(x), x)` in the primaries, with `root` the intercept in them.
    fn on_primaries(&self, root: &Self, slope_axis: usize) -> Self {
        let p = root.gradient.len();
        let mut out = Self::zero(p);
        out.value = self.value;
        for i in 0..p {
            out.gradient[i] = self.gradient[0] * root.gradient[i];
            if i >= slope_axis {
                out.gradient[i] = out.gradient[i] + self.gradient[i - slope_axis + 1];
            }
            for j in 0..=i {
                out.hessian[at(i, j)] = self.chained(&root.gradient, slope_axis, i, j)
                    + self.gradient[0] * root.hessian[at(i, j)];
            }
        }
        out
    }
}

struct Node {
    z: f64,
    eta: f64,
    /// `φ(η)` times the node's weight, over the calibration's target.
    density: f64,
    /// `h(z)`.
    warp: f64,
    /// `w` and its derivatives at `u(z)`.
    link: [f64; TERMS],
}

/// Where a link cell's edge stood when the nodes were laid. Moving it by `u = da + z·db` adds
/// `∇u∇uᵀ·weight·u³` to the Hessian of `∂F/∂a`.
struct Kink {
    z: f64,
    weight: f64,
}

/// The index at a set of scores, with the basis of both deviations there.
struct Nodes {
    nodes: Vec<Node>,
    /// `H_j(z)`, node by node.
    warp_basis: Vec<f64>,
    /// `W_j` and its derivatives at `u(z)`, node by node.
    link_basis: Vec<[f64; TERMS]>,
    kinks: Vec<Kink>,
    warps: usize,
    links: usize,
    scale: f64,
}

/// Where a contraction reads the index: the intercept and the slope along the directions.
struct Position<'d, T> {
    a: T,
    b: T,
    directions: &'d [&'d Array1<f64>],
    /// The primary of the slope, which the warp's and then the deviation's coefficients follow.
    slope_axis: usize,
}

impl<T> Position<'_, T> {
    fn motion(&self, along: impl Fn(&Array1<f64>) -> f64) -> Motion {
        self.directions.iter().map(|&direction| along(direction)).collect()
    }
}

/// The index at one node along the directions, in the variables `(a, b, β_h, β_w)`.
struct Local<T> {
    eta: T,
    chi: T,
    /// `∇η` without its zeros, ascending.
    gradient: SmallVec<[(usize, T); 24]>,
    /// `∇χ`, which is also how `u` bends `η` ([`Jet::add_bend`]).
    bend: SmallVec<[(usize, T); 16]>,
    /// How `u` bends `χ`.
    twist: SmallVec<[(usize, T); 16]>,
    /// `∂²η/∂b∂β_h`.
    warp: SmallVec<[(usize, f64); 16]>,
}

impl Nodes {
    /// The nodes of the calibration at the intercept `a`, whose target is `e^{log_target}`.
    fn of_calibration(
        index: &FlexIndex<'_>,
        law: CalibrationLaw<'_>,
        a: f64,
        sign: f64,
        log_target: f64,
    ) -> Result<Self, String> {
        let mut nodes = Self::empty(index);
        let ln_tau = std::f64::consts::TAU.ln();
        let mut fifth = 0.0;
        index.for_each_piece(law, a, sign, NODE_DEGREE, |piece| {
            let before = fifth;
            fifth = 120.0 * piece.link.coefficients[5];
            let jump = before - fifth;
            if let Some(z) = piece.edge.filter(|_| jump != 0.0) {
                let [eta, ..] = index.at(a, z);
                let density = (-0.5 * (z * z + eta * eta) - ln_tau - log_target).exp();
                let weight = -density * index.scale * jump / (6.0 * index.slope);
                nodes.kinks.push(Kink { z, weight });
            }
            nodes.push(index, a, &piece, |log_weight, eta| {
                (log_weight - 0.5 * (eta * eta + ln_tau) - log_target).exp()
            })
        })?;
        Ok(nodes)
    }

    /// The one score `z`.
    fn observed(index: &FlexIndex<'_>, a: f64, z: f64) -> Result<Self, String> {
        let mut nodes = Self::empty(index);
        let [warp, link] = index.spans(a, z);
        let piece = Piece { probe: z, warp, link, edge: None, nodes: &[(z, 0.0)] };
        nodes.push(index, a, &piece, |_, _| 1.0)?;
        Ok(nodes)
    }

    fn empty(index: &FlexIndex<'_>) -> Self {
        let [warps, links] = index.widths();
        Self {
            nodes: Vec::new(),
            warp_basis: Vec::new(),
            link_basis: Vec::new(),
            kinks: Vec::new(),
            warps,
            links,
            scale: index.scale,
        }
    }

    fn push(
        &mut self,
        index: &FlexIndex<'_>,
        a: f64,
        piece: &Piece<'_>,
        density: impl Fn(f64, f64) -> f64,
    ) -> Result<(), String> {
        let [warps, links] = index.bases(a, piece.probe)?;
        for &(z, log_weight) in piece.nodes {
            let u = a + index.slope * z;
            let ([warp], link) = (piece.warp.derivatives(z), piece.link.derivatives::<TERMS>(u));
            let eta = index.scale * (u + index.slope * warp + link[0]);
            self.nodes.push(Node { z, eta, density: density(log_weight, eta), warp, link });
            self.warp_basis.extend(warps.iter().map(|span| span.derivatives::<1>(z)[0]));
            self.link_basis.extend(links.iter().map(|span| span.derivatives::<TERMS>(u)));
        }
        Ok(())
    }

    fn warp_basis(&self, n: usize) -> &[f64] {
        &self.warp_basis[n * self.warps..][..self.warps]
    }

    fn link_basis(&self, n: usize) -> &[[f64; TERMS]] {
        &self.link_basis[n * self.links..][..self.links]
    }

    /// `h(z)` along the directions.
    fn warp<T: Along>(&self, n: usize, position: &Position<'_, T>) -> T {
        let first = position.slope_axis + 1;
        let motion = position.motion(|direction| {
            let basis = self.warp_basis(n).iter().enumerate();
            basis.map(|(j, value)| direction[first + j] * value).sum()
        });
        T::moving(self.nodes[n].warp, &motion)
    }

    /// `w⁽ᵐ⁾(u)` along the directions, with `powers[k] = (u − u₀)ᵏ/k!`.
    fn link<T: Along>(&self, n: usize, position: &Position<'_, T>, powers: &[T; 4], m: usize) -> T {
        let first = position.slope_axis + 1 + self.warps;
        let mut sum = T::constant(0.0);
        for (order, &power) in (m..TERMS).zip(&powers[..=T::DIRECTIONS]) {
            let motion = position.motion(|direction| {
                let basis = self.link_basis(n).iter().enumerate();
                basis.map(|(j, stack)| direction[first + j] * stack[order]).sum()
            });
            sum = sum + T::moving(self.nodes[n].link[order], &motion) * power;
        }
        sum
    }

    /// `u = a + b·z` along the directions with the powers of its motion, `(u − u₀)ᵏ/k!`.
    fn argument<T: Along>(&self, n: usize, position: &Position<'_, T>) -> (T, [T; 4]) {
        let u = position.a + position.b.scale(self.nodes[n].z);
        let motion = u - T::constant(u.value());
        let square = (motion * motion).scale(0.5);
        let cube = (square * motion).scale(1.0 / 3.0);
        (u, [T::constant(1.0), motion, square, cube])
    }

    /// `(Σ_n ω_n·[Φ(η_n) − Φ(η_n⁰)])` over the target, `η⁰` where the nodes were laid.
    fn mass<T: Along>(&self, position: &Position<'_, T>) -> T {
        let mut sum = T::constant(0.0);
        for (n, node) in self.nodes.iter().enumerate() {
            let (u, powers) = self.argument(n, position);
            let index = u + position.b * self.warp(n, position) + self.link(n, position, &powers, 0);
            let [d1, d2, d3, _] = hermite(node.eta);
            let probability = index.scale(self.scale).compose(&[0.0, d1, d2, d3]);
            sum = sum + probability.scale(node.density);
        }
        sum
    }

    fn local<T: Along>(&self, n: usize, position: &Position<'_, T>) -> Local<T> {
        let (s, z) = (self.scale, self.nodes[n].z);
        let (u, powers) = self.argument(n, position);
        let warp = self.warp(n, position);
        let [w, w1, w2, w3] = [0, 1, 2, 3].map(|m| self.link(n, position, &powers, m).scale(s));
        let eta = (u + position.b * warp).scale(s) + w;
        let chi = T::constant(s) + w1;
        let mut local = Local {
            eta,
            chi,
            gradient: SmallVec::from_slice(&[(0, chi), (1, chi.scale(z) + warp.scale(s))]),
            bend: SmallVec::from_slice(&[(0, w2), (1, w2.scale(z))]),
            twist: SmallVec::from_slice(&[(0, w3), (1, w3.scale(z))]),
            warp: SmallVec::new(),
        };
        for (j, &value) in self.warp_basis(n).iter().enumerate() {
            if value != 0.0 {
                local.gradient.push((2 + j, position.b.scale(s * value)));
                local.warp.push((2 + j, s * value));
            }
        }
        for (j, stack) in self.link_basis(n).iter().enumerate() {
            let along = |m: usize| {
                let mut sum = T::constant(0.0);
                for (&derivative, &power) in stack[m..].iter().zip(&powers[..=T::DIRECTIONS]) {
                    sum = sum + power.scale(s * derivative);
                }
                sum
            };
            let t = 2 + self.warps + j;
            if stack.iter().any(|&derivative| derivative != 0.0) {
                local.gradient.push((t, along(0)));
            }
            if stack[1..].iter().any(|&derivative| derivative != 0.0) {
                local.bend.push((t, along(1)));
                local.twist.push((t, along(2)));
            }
        }
        local
    }

    /// Adds `Σ_n e_n·∇η_n + c_n·∇χ_n`, `[e_n, c_n] = weights(node)`, in the variables after the
    /// intercept: the slope `b` and the coefficients of the warp and of the link deviation.
    fn add_gradients(&self, b: f64, weights: impl Fn(&Node) -> [f64; 2], out: &mut [f64]) {
        for (n, node) in self.nodes.iter().enumerate() {
            let [by_eta, by_chi] = weights(node).map(|weight| weight * self.scale);
            let [_, w1, w2, ..] = node.link;
            out[0] += by_eta * (node.z * (1.0 + w1) + node.warp) + by_chi * node.z * w2;
            for (sum, value) in out[1..].iter_mut().zip(self.warp_basis(n)) {
                *sum += by_eta * b * value;
            }
            for (sum, stack) in out[1 + self.warps..].iter_mut().zip(self.link_basis(n)) {
                *sum += by_eta * stack[0] + by_chi * stack[1];
            }
        }
    }

    /// `F` and, where asked for, `∂F/∂a`, both over the target. `F`'s value is left out.
    fn calibration<T: Along>(
        &self,
        position: &Position<'_, T>,
        with_density: bool,
    ) -> (Jet<T>, Option<Jet<T>>) {
        let variables = 2 + self.warps + self.links;
        let mut mass: Jet<T> = Jet::zero(variables);
        let mut slope = with_density.then(|| Jet::zero(variables));
        let mut half: SmallVec<[T; 24]> = SmallVec::new();
        for (n, node) in self.nodes.iter().enumerate() {
            let Local { eta, chi, gradient, bend, twist, warp } = self.local(n, position);
            let density = eta.compose(&hermite(node.eta)).scale(node.density);
            let steep = density * eta;
            mass.add_bend(density, node.z, &bend);
            for &(t, value) in &warp {
                mass.add(t, 1, density.scale(value));
            }
            for (k, &(t, value)) in gradient.iter().enumerate() {
                mass.gradient[t] = mass.gradient[t] + density * value;
                let left = steep * value;
                for &(v, other) in &gradient[..=k] {
                    let slot = &mut mass.hessian[at(t, v)];
                    *slot = *slot - left * other;
                }
            }
            // ∂/∂a of the above: φ·[∇²χ − ηχ·∇²η] + v·rᵀ + r·vᵀ with v = ∇η and
            // r = φ·[½(η² − 1)χ·v − η·∇χ].
            if let Some(slope) = &mut slope {
                slope.add_bend(density, node.z, &twist);
                let turn = steep.scale(-1.0) * chi;
                slope.add_bend(turn, node.z, &bend);
                for &(t, value) in &warp {
                    slope.add(t, 1, turn.scale(value));
                }
                let share = ((steep * eta - density) * chi).scale(0.5);
                half.clear();
                let mut bends = bend.iter().peekable();
                for &(t, value) in &gradient {
                    let mut term = share * value;
                    if let Some(&(_, slope)) = bends.next_if(|(v, _)| *v == t) {
                        term = term - steep * slope;
                    }
                    half.push(term);
                }
                for (k, &(t, value)) in gradient.iter().enumerate() {
                    for (&(v, other), &term) in gradient[..=k].iter().zip(&half) {
                        slope.add(t, v, value * term + half[k] * other);
                    }
                }
            }
        }
        if let Some(slope) = &mut slope {
            for kink in &self.kinks {
                let u = position.a + position.b.scale(kink.z);
                let motion = u - T::constant(u.value());
                let block = (motion * motion * motion).scale(kink.weight);
                slope.add_bend(block, kink.z, &[(0, T::constant(1.0)), (1, T::constant(1.0))]);
            }
            slope.value = mass.gradient[0];
            for t in 0..variables {
                slope.gradient[t] = mass.hessian[at(t, 0)];
            }
        }
        (mass, slope)
    }

    /// `η` and `χ` at the one score of [`Self::observed`].
    fn index<T: Along>(&self, position: &Position<'_, T>) -> [Jet<T>; 2] {
        let variables = 2 + self.warps + self.links;
        let z = self.nodes[0].z;
        let one = T::constant(1.0);
        let local = self.local(0, position);
        let [mut eta, mut chi]: [Jet<T>; 2] = [Jet::zero(variables), Jet::zero(variables)];
        eta.value = local.eta;
        for &(t, value) in &local.gradient {
            eta.gradient[t] = value;
        }
        eta.add_bend(one, z, &local.bend);
        for &(t, value) in &local.warp {
            eta.add(t, 1, T::constant(value));
        }
        chi.value = local.chi;
        for &(t, value) in &local.bend {
            chi.gradient[t] = value;
        }
        chi.add_bend(one, z, &local.twist);
        [eta, chi]
    }
}

/// A row at its entry or its exit.
struct Timepoint {
    a: f64,
    b: f64,
    q: f64,
    q_axis: usize,
    slope_axis: usize,
    primaries: usize,
    /// `φ(q)` over the calibration's target.
    target_density: f64,
    /// `∂F/∂a` over the target.
    slope: f64,
    calibration: Nodes,
    observed: Nodes,
    /// Whether the row reads `∂F/∂a`.
    with_density: bool,
}

/// What the row reads of a timepoint, in the primaries.
struct TimepointJets<T> {
    eta: Jet<T>,
    chi: Jet<T>,
    /// `∂F/∂a` over the target.
    density: Option<Jet<T>>,
    /// The intercept's gradient.
    root: Vec<T>,
}

impl Timepoint {
    fn along<T: Along>(&self, directions: &[&Array1<f64>]) -> TimepointJets<T> {
        let g = self.slope_axis;
        let mut position =
            Position { a: T::constant(self.a), b: T::constant(self.b), directions, slope_axis: g };
        position.b = T::moving(self.b, &position.motion(|direction| direction[g]));
        let q = T::moving(self.q, &position.motion(|direction| direction[self.q_axis]));
        let stack = hermite(self.q);
        let target_density = q.compose(&stack).scale(self.target_density);
        let target = q.compose(&[0.0, stack[0], stack[1], stack[2]]).scale(self.target_density);
        // Each step settles the intercept along one direction more.
        for _ in 0..T::DIRECTIONS {
            let gap = self.calibration.mass(&position) - target;
            position.a = position.a - gap.scale(1.0 / self.slope);
        }

        let (mass, density) = self.calibration.calibration(&position, self.with_density);
        let i = 1.0 / mass.gradient[0].value();
        let inverse = mass.gradient[0].compose(&[i, -i * i, 2.0 * i * i * i, -6.0 * i * i * i * i]);
        let zero = T::constant(0.0);
        let mut root = Jet::zero(self.primaries);
        for axis in g..self.primaries {
            root.gradient[axis] = zero - mass.gradient[axis - g + 1] * inverse;
        }
        root.gradient[self.q_axis] = target_density * inverse;
        for i in 0..self.primaries {
            for j in 0..=i {
                let mut bend = mass.chained(&root.gradient, g, i, j);
                if i == self.q_axis && j == self.q_axis {
                    bend = bend + q * target_density;
                }
                root.hessian[at(i, j)] = zero - bend * inverse;
            }
        }
        let [eta, chi] = self.observed.index(&position).map(|jet| jet.on_primaries(&root, g));
        let density = density.map(|jet| jet.on_primaries(&root, g));
        TimepointJets { eta, chi, density, root: root.gradient }
    }

    /// Adds the gradient of `G = e·η + c·χ + d·D` in the primaries, `[e, c, d] = by` and `D = ∂F/∂a`.
    ///
    /// The intercept moves by `∂_aF·da = φ(q)·dq − ∂_xF·dx`. With `λ = −∂_aG/∂_aF` the gradient is
    /// therefore that of `G + λF` with the intercept held, less `λ·φ(q)` in `q`: one number stands for
    /// the intercept's motion in all primaries, and one sum over the nodes gives them all.
    fn add_gradient(&self, by: [f64; 3], out: &mut [f64]) {
        let [by_eta, by_chi, by_density] = by;
        let scale = self.calibration.scale;
        let chi = |node: &Node| scale * (1.0 + node.link[1]);
        let bend = |node: &Node| scale * node.link[2];
        let observed = &self.observed.nodes[0];
        let mut by_intercept = by_eta * chi(observed) + by_chi * bend(observed);
        if by_density != 0.0 {
            let moved = |node: &Node| node.density * (bend(node) - node.eta * chi(node) * chi(node));
            by_intercept += by_density * self.calibration.nodes.iter().map(moved).sum::<f64>();
        }
        let hold = -by_intercept / self.slope;
        out[self.q_axis] -= hold * self.target_density;
        let out = &mut out[self.slope_axis..];
        self.observed.add_gradients(self.b, |_| [by_eta, by_chi], out);
        let held = |node: &Node| {
            [hold - by_density * node.eta * chi(node), by_density].map(|by| by * node.density)
        };
        self.calibration.add_gradients(self.b, held, out);
    }
}

/// Where a flexible row is read: the marginal indices `[q₀, q₁, q̇₁]`, the slope, and the score
/// warp's and the link deviation's coefficients.
#[derive(Clone, Copy)]
pub(crate) struct FlexRowPoint<'a> {
    pub(crate) q: [f64; 3],
    pub(crate) slope: f64,
    pub(crate) beta_h: Option<&'a Array1<f64>>,
    pub(crate) beta_w: Option<&'a Array1<f64>>,
}

/// A flexible row at one point: its value, and its nodes, from which every derivative in its
/// primaries is read.
pub(crate) struct FlexRow {
    /// `None` for a row that enters at the time origin (gam#2336).
    entry: Option<Timepoint>,
    exit: Timepoint,
    q1: f64,
    qd1: f64,
    q1_axis: usize,
    qd1_axis: usize,
    /// `w·d`.
    event: f64,
    /// The derivatives of the row's terms in `η₀`, `η₁`, `χ₁`, `D₁` and `q̇₁`.
    stacks: [[f64; 6]; 5],
    value: f64,
}

impl FlexRow {
    pub(crate) fn value(&self) -> f64 {
        self.value
    }

    /// `∇ℓ`, without any second derivative.
    pub(crate) fn gradient(&self) -> Array1<f64> {
        let [entry_stack, exit_stack, chi_stack, density_stack, rate_stack] = &self.stacks;
        let mut out = vec![0.0; self.exit.primaries];
        if let Some(entry) = &self.entry {
            entry.add_gradient([entry_stack[1], 0.0, 0.0], &mut out);
        }
        self.exit.add_gradient([exit_stack[1], chi_stack[1], density_stack[1]], &mut out);
        out[self.q1_axis] += self.marginal_stack()[1];
        out[self.qd1_axis] += rate_stack[1];
        out.into()
    }

    /// `∇²ℓ`.
    pub(crate) fn hessian(&self) -> Array2<f64> {
        let (p, lower) = (self.exit.primaries, self.jet::<f64>(&[]).hessian);
        Array2::from_shape_fn((p, p), |(i, j)| lower[at(i.max(j), i.min(j))])
    }

    /// `∇³ℓ[u]`.
    pub(crate) fn third(&self, u: &Array1<f64>) -> Array2<f64> {
        self.contracted::<Dual<f64>>(&[], &[u]).remove(0)
    }

    /// `∇³ℓ[u]` for every `u`.
    pub(crate) fn thirds(&self, along: &[&Array1<f64>]) -> Vec<Array2<f64>> {
        match along {
            [u] => vec![self.third(u)],
            _ => self.contracted::<Fan>(&[], along),
        }
    }

    /// `∇³ℓ[e_k]` for every primary `k`.
    pub(crate) fn third_axes(&self) -> Vec<Array2<f64>> {
        self.over_axes::<Fan>(&[])
    }

    /// `∇⁴ℓ[u, v]`.
    pub(crate) fn fourth(&self, u: &Array1<f64>, v: &Array1<f64>) -> Array2<f64> {
        self.contracted::<Dual<Dual<f64>>>(&[u], &[v]).remove(0)
    }

    /// `∇⁴ℓ[u, e_k]` for every primary `k`.
    pub(crate) fn fourth_axes(&self, u: &Array1<f64>) -> Vec<Array2<f64>> {
        self.over_axes::<Dual<Fan>>(&[u])
    }

    /// `∇⁵ℓ[u, v, e_k]` for every primary `k`.
    pub(crate) fn fifth_axes(&self, u: &Array1<f64>, v: &Array1<f64>) -> Vec<Array2<f64>> {
        self.over_axes::<Dual<Dual<Fan>>>(&[u, v])
    }

    /// The contractions along `shared` and every primary axis.
    fn over_axes<T: Along>(&self, shared: &[&Array1<f64>]) -> Vec<Array2<f64>> {
        let axes: Vec<_> = unit_vectors(self.exit.primaries).collect();
        self.contracted::<T>(shared, &axes.iter().collect::<Vec<_>>())
    }

    /// The contractions along `shared` and each of `last`.
    fn contracted<T: Along>(
        &self,
        shared: &[&Array1<f64>],
        last: &[&Array1<f64>],
    ) -> Vec<Array2<f64>> {
        let p = self.exit.primaries;
        let mut out = Vec::with_capacity(last.len());
        for last in last.chunks(T::WIDTH) {
            let hessian = self.jet::<T>(&[shared, last].concat()).hessian;
            for lane in 0..last.len() {
                let entry = |(i, j): (usize, usize)| {
                    hessian[at(i.max(j), i.min(j))].contraction(lane)
                };
                out.push(Array2::from_shape_fn((p, p), entry));
            }
        }
        out
    }

    /// The derivatives of the event's `½q₁²`.
    fn marginal_stack(&self) -> [f64; 6] {
        [0.5 * self.q1 * self.q1, self.q1, 1.0, 0.0, 0.0, 0.0].map(|d| self.event * d)
    }

    fn jet<T: Along>(&self, directions: &[&Array1<f64>]) -> Jet<T> {
        let [entry_stack, exit_stack, chi_stack, density_stack, rate_stack] = &self.stacks;
        let mut nll = Jet::zero(self.exit.primaries);
        if let Some(entry) = &self.entry {
            nll.add_composed(&entry.along::<T>(directions).eta, entry_stack);
        }
        let exit = self.exit.along::<T>(directions);
        nll.add_composed(&exit.eta, exit_stack);
        if let Some(density) = &exit.density {
            nll.add_composed(&exit.chi, chi_stack);
            nll.add_composed(density, density_stack);
            let moving = |value: f64, axis: usize| {
                let motion: Motion = directions.iter().map(|d| d[axis]).collect();
                T::moving(value, &motion)
            };
            for (value, axis, stack) in [
                (self.q1, self.q1_axis, &self.marginal_stack()),
                (self.qd1, self.qd1_axis, rate_stack),
            ] {
                let argument = moving(value, axis);
                let [f0, f1, f2] = [0, 1, 2].map(|k| argument.compose(&stack[k..]));
                nll.value = nll.value + f0;
                nll.gradient[axis] = nll.gradient[axis] + f1;
                nll.add(axis, axis, f2);
            }
        }
        nll
    }
}

/// Refuses an event whose index does not rise with the intercept at its own score.
pub(super) fn require_positive_chi(row: usize, chi: f64) -> Result<(), String> {
    if !chi.is_finite() || chi <= 0.0 {
        return Err(SurvivalMarginalSlopeError::NumericalFailure {
            reason: format!(
                "survival marginal-slope row {row} produced non-positive observed chi1={chi:.3e}"
            ),
        }
        .into());
    }
    Ok(())
}

impl SurvivalMarginalSlopeFamily {
    /// Row `row` at its entry or its exit, whichever `slot` names.
    fn flex_timepoint(
        &self,
        row: usize,
        primary: &FlexPrimarySlices,
        point: &FlexRowPoint<'_>,
        slot: SurvivalInterceptSlotKind,
        with_density: bool,
    ) -> Result<Timepoint, String> {
        let (q, q_axis) = match slot {
            SurvivalInterceptSlotKind::Entry => (point.q[0], primary.q0),
            SurvivalInterceptSlotKind::Exit => (point.q[1], primary.q1),
        };
        let FlexRowPoint { slope: b, beta_h, beta_w, .. } = *point;
        let (a, _) =
            self.solve_row_survival_intercept_with_slot(q, b, beta_h, beta_w, Some((row, slot)))?;
        let deviations = self.flex_deviations(beta_h, beta_w)?;
        let index = deviations.at_slope(b);
        let grid = self.flex_law_grid(Some(row))?;
        if let (None, Some(link)) = (grid, index.link)
            && link.runtime.degree() < LINK_DEGREE
        {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "a flexible survival row on a Gaussian score needs a link deviation of degree \
                     {LINK_DEGREE}, got one of degree {}",
                    link.runtime.degree()
                ),
            }
            .into());
        }
        let law = CalibrationLaw::declared(grid);
        let log_target = crate::probability::normal_logcdf(-q.abs());
        let sign = if q >= 0.0 { -1.0 } else { 1.0 };
        let calibration = Nodes::of_calibration(&index, law, a, sign, log_target)?;
        let slope: f64 = calibration
            .nodes
            .iter()
            .map(|node| node.density * index.scale * (1.0 + node.link[1]))
            .sum();
        if !slope.is_finite() || slope <= 0.0 {
            return Err(SurvivalMarginalSlopeError::NumericalFailure {
                reason: format!(
                    "survival marginal-slope row {row}: the calibration's slope in the intercept is \
                     {slope:.3e} of its target at intercept {a:.6e} and slope {b:.6e}"
                ),
            }
            .into());
        }
        Ok(Timepoint {
            a,
            b,
            q,
            q_axis,
            slope_axis: primary.g,
            primaries: primary.total,
            target_density: (-0.5 * (q * q + std::f64::consts::TAU.ln()) - log_target).exp(),
            slope,
            calibration,
            observed: Nodes::observed(&index, a, self.observed_score_projection(row))?,
            with_density,
        })
    }

    /// Row `row` at the fit's current states and the marginal indices `q`.
    pub(crate) fn flex_row(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        primary: &FlexPrimarySlices,
        q: [f64; 3],
    ) -> Result<FlexRow, String> {
        self.flex_row_at(row, primary, &self.flex_row_point(row, block_states, q)?)
    }

    /// Where row `row` is read at the fit's current states and the marginal indices `q`.
    pub(super) fn flex_row_point<'a>(
        &self,
        row: usize,
        block_states: &'a [ParameterBlockState],
        q: [f64; 3],
    ) -> Result<FlexRowPoint<'a>, String> {
        Ok(FlexRowPoint {
            q,
            slope: block_states[2].eta[row],
            beta_h: self.flex_score_beta(block_states)?,
            beta_w: self.flex_link_beta(block_states)?,
        })
    }

    /// Refuses a row whose marginal index does not rise at its exit.
    pub(super) fn require_rising_index(&self, row: usize, qd1: f64) -> Result<(), String> {
        if survival_derivative_guard_violated(qd1, self.derivative_guard) {
            return Err(SurvivalMarginalSlopeError::MonotonicityViolation {
                reason: format!(
                    "survival marginal-slope monotonicity violated at row {row}: qd1={qd1:.3e} < guard={:.3e}",
                    self.derivative_guard
                ),
            }
            .into());
        }
        Ok(())
    }

    /// [`Self::flex_row`] at an explicit point.
    pub(crate) fn flex_row_at(
        &self,
        row: usize,
        primary: &FlexPrimarySlices,
        point: &FlexRowPoint<'_>,
    ) -> Result<FlexRow, String> {
        let [_, q1, qd1] = point.q;
        self.require_rising_index(row, qd1)?;
        let entry_weight = self.entry_weight(row);
        let event = self.weights[row] * self.event[row];
        let censored = self.weights[row] * (1.0 - self.event[row]);
        let entry = (entry_weight != 0.0)
            .then(|| {
                let slot = SurvivalInterceptSlotKind::Entry;
                self.flex_timepoint(row, primary, point, slot, false)
            })
            .transpose()?;
        let slot = SurvivalInterceptSlotKind::Exit;
        let exit = self.flex_timepoint(row, primary, point, slot, event != 0.0)?;

        let mut stacks = [[0.0; 6]; 5];
        if let Some(entry) = &entry {
            stacks[0] = survival_stack(entry.observed.nodes[0].eta)?.map(|d| entry_weight * d);
        }
        let observed = &exit.observed.nodes[0];
        if censored != 0.0 {
            stacks[1] = survival_stack(observed.eta)?.map(|d| -censored * d);
        }
        let mut value = 0.0;
        if event != 0.0 {
            let (eta, chi) = (observed.eta, exit.observed.scale * (1.0 + observed.link[1]));
            require_positive_chi(row, chi)?;
            for (slot, term) in stacks[1].iter_mut().zip([0.5 * eta * eta, eta, 1.0]) {
                *slot += event * term;
            }
            stacks[2] = ln_stack(chi).map(|d| -event * d);
            stacks[3] = ln_stack(exit.slope).map(|d| event * d);
            stacks[4] = ln_stack(qd1).map(|d| -event * d);
            // The density normalization is read over its target `Φ(−|q₁|)`.
            let log_target = crate::probability::normal_logcdf(-q1.abs());
            value = event * (0.5 * q1 * q1 + std::f64::consts::TAU.ln() + log_target);
        }
        value += stacks.iter().map(|stack| stack[0]).sum::<f64>();
        Ok(FlexRow {
            entry,
            exit,
            q1,
            qd1,
            q1_axis: primary.q1,
            qd1_axis: primary.qd1,
            event,
            stacks,
            value,
        })
    }
}
