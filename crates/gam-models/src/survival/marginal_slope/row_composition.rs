//! Exact derivatives of the joint objective of a single-slope family through one composition per row.
//!
//! A row's negative log-likelihood is `ℓ(G(ζ))`. The row coordinate ζ is affine in β. Its
//! z block holds the entry index `h₀`, the exit index `h₁`, the raw derivative index `d`
//! and the wiggle coefficients γ; after it come the linear primaries, which are the slope
//! channels and the identity-mapped flex coordinates. `G` maps ζ to the primaries. Only three of
//! them can be nonlinear: `q₀ = h₀ + B(h₀)·γ`, `q₁ = h₁ + B(h₁)·γ` and `q̇₁ = (1 + B'(h₁)·γ)·d`,
//! and each is at most linear in γ and in `d`. Without a time wiggle there is no γ, and `G` is the
//! identity.
//!
//! With `Ã` the ζ image of the coefficients, a row contributes `Ãᵀ∇_ζ(ℓ∘G)` to the joint score and
//! `Ãᵀ∇²_ζ(ℓ∘G)Ã` to the joint Hessian. An axis `x` (a coefficient direction, a design
//! hyperparameter or a baseline-chart coordinate) moves ζ by `w_x`, and a design hyperparameter also
//! moves `Ã` by `Ã_x`. A pair of axes has the second motions `w_xy` and `Ã_xy`. Every derivative of
//! the joint terms along axes is the product rule over these motions, so one routine per order
//! serves every kind of axis (gam#2893, gam#3061, gam#3304).
//!
//! Each derivative of the composition is Faà di Bruno over the set partitions of the two free
//! axes and the directions: 5 for the third, 15 for the fourth, 52 for the fifth. When a
//! partition puts both free axes in one block, the ℓ contraction of the other blocks weights a
//! curvature of `G` over both axes. When it separates them, an ℓ derivative sits between two
//! one-axis derivatives of `G`. Every derivative of `G` has a closed form in the wiggle basis
//! derivatives. Every ℓ contraction is linear in the ζ-axis direction. So a sweep over every
//! coefficient axis contracts once per primary axis, assembles once per ζ axis, and pulls back once
//! per coefficient axis.

use super::*;
use crate::custom_family::{CustomFamilyBlockPsiDerivative, PsiDesignMap};
use crate::survival::construction::SurvivalBaselineOffsetGeometry;
use super::timepoint_exact::flex_row::LANES;
use super::timepoint_exact::flex_row::trace::{Pairs, TraceFrame, TracedMarginal};

/// z-block positions of the entry index, the exit index and the raw derivative index; the
/// wiggle coefficients follow.
const ZETA_H0: usize = 0;
const ZETA_H1: usize = 1;
const ZETA_DR: usize = 2;
const ZETA_GAMMA: usize = 3;
/// The wiggle basis derivatives `B⁽⁰⁾..B⁽⁶⁾`: the fifth derivative of `q̇₁` reaches `m₆`.
const WIGGLE_ORDERS: usize = 7;
/// Timepoint indices.
const ENTRY: usize = 0;
const EXIT: usize = 1;

/// A joint objective, its coefficient score and its coefficient Hessian, or one derivative of all
/// three.
pub(crate) type JointTerms = (f64, Array1<f64>, Array2<f64>);

/// A hyperparameter that moves the offsets or the designs of the row program.
#[derive(Clone, Copy)]
pub(crate) enum PsiAxis<'a> {
    Design {
        blocks: &'a [Vec<CustomFamilyBlockPsiDerivative>],
        index: usize,
    },
    BaselineChart(usize),
}

/// An axis the joint objective is differentiated along.
#[derive(Clone, Copy)]
pub(crate) enum JointAxis<'a> {
    Coefficients(&'a Array1<f64>),
    Psi(PsiAxis<'a>),
}

/// One timepoint's basis derivative rows `B⁽ᵏ⁾(h)` and `m_k = B⁽ᵏ⁾(h)·γ`, with `m₁` carrying the
/// identity of `q = h + B(h)·γ`.
struct Side {
    h: f64,
    basis: Vec<Array1<f64>>,
    m: [f64; WIGGLE_ORDERS],
}

/// A row's index geometry on both timepoints.
struct IndexGeometry {
    sides: [Side; 2],
    dr: f64,
    gamma_width: usize,
}

/// The z-block image of a ζ direction: on each timepoint its index component and `B⁽ᵏ⁾(h)·γ` of its
/// wiggle component at every order `k`, and its derivative-index component.
struct ZetaDirection {
    h: [f64; 2],
    b: [[f64; WIGGLE_ORDERS]; 2],
    dr: f64,
}

/// The members of a subset mask over at most three directions.
fn members(set: u8) -> impl Iterator<Item = usize> {
    (0..3usize).filter(move |&j| set & (1 << j) != 0)
}

/// `Π_{j∈S} h_j` on one timepoint.
fn side_product(dirs: &[&ZetaDirection], side: usize, set: u8) -> f64 {
    members(set).map(|j| dirs[j].h[side]).product()
}

fn every(dirs: &[&ZetaDirection]) -> u8 {
    (1 << dirs.len()) - 1
}

impl IndexGeometry {
    fn direction(&self, z: ArrayView1<'_, f64>) -> ZetaDirection {
        let gamma = z.slice(s![ZETA_GAMMA..]);
        ZetaDirection {
            h: [z[ZETA_H0], z[ZETA_H1]],
            b: std::array::from_fn(|side| {
                let basis = &self.sides[side].basis;
                std::array::from_fn(|k| basis.get(k).map_or(0.0, |row| row.dot(&gamma)))
            }),
            dr: z[ZETA_DR],
        }
    }

    /// `D^{|S|} m_k [S]` on one timepoint,
    /// `m_{k+|S|}·Π_{j∈S} h_j + Σ_{j∈S} (B^{(k+|S|−1)}·γ_j)·Π_{i∈S∖j} h_i`.
    /// `m_k` is linear in γ and `h` is affine in β, so no other term survives.
    fn moved_m(&self, dirs: &[&ZetaDirection], side: usize, k: usize, set: u8) -> f64 {
        let size = set.count_ones() as usize;
        let mut value = self.sides[side].m[k + size] * side_product(dirs, side, set);
        for j in members(set) {
            value += dirs[j].b[side][k + size - 1] * side_product(dirs, side, set & !(1 << j));
        }
        value
    }

    /// `D^{|S|} (m_k(h₁)·d) [S]`.
    fn moved_rate(&self, dirs: &[&ZetaDirection], k: usize) -> f64 {
        let set = every(dirs);
        let mut value = self.moved_m(dirs, EXIT, k, set) * self.dr;
        for j in members(set) {
            value += dirs[j].dr * self.moved_m(dirs, EXIT, k, set & !(1 << j));
        }
        value
    }

    /// `D^{|S|} (B⁽ᵏ⁾_l(h₁)·d) [S]`.
    fn moved_rate_basis(&self, dirs: &[&ZetaDirection], k: usize, l: usize) -> f64 {
        let set = every(dirs);
        let basis = &self.sides[EXIT].basis;
        let mut value = basis[k + dirs.len()][l] * side_product(dirs, EXIT, set) * self.dr;
        for j in members(set) {
            value += dirs[j].dr
                * basis[k + dirs.len() - 1][l]
                * side_product(dirs, EXIT, set & !(1 << j));
        }
        value
    }

    /// `Dⁿ(q₀, q₁, q̇₁)[dirs]` for at least one direction.
    fn q_derivative(&self, dirs: &[&ZetaDirection]) -> [f64; 3] {
        let set = every(dirs);
        [
            self.moved_m(dirs, ENTRY, 0, set),
            self.moved_m(dirs, EXIT, 0, set),
            self.moved_rate(dirs, 1),
        ]
    }

    /// `D^{1+n}(q₀, q₁, q̇₁)[·, dirs]` over the z-block axes, one row per nonlinear primary.
    fn q_rows(&self, dirs: &[&ZetaDirection]) -> Array2<f64> {
        let set = every(dirs);
        let products = [ENTRY, EXIT].map(|side| side_product(dirs, side, set));
        let mut rows = Array2::<f64>::zeros((3, ZETA_GAMMA + self.gamma_width));
        rows[[0, ZETA_H0]] = self.moved_m(dirs, ENTRY, 1, set);
        rows[[1, ZETA_H1]] = self.moved_m(dirs, EXIT, 1, set);
        rows[[2, ZETA_H1]] = self.moved_rate(dirs, 2);
        rows[[2, ZETA_DR]] = self.moved_m(dirs, EXIT, 1, set);
        for l in 0..self.gamma_width {
            for side in [ENTRY, EXIT] {
                rows[[side, ZETA_GAMMA + l]] = self.sides[side].basis[dirs.len()][l] * products[side];
            }
            rows[[2, ZETA_GAMMA + l]] = self.moved_rate_basis(dirs, 1, l);
        }
        rows
    }

    /// `D^{2+n}(q₀, q₁, q̇₁)[·, ·, dirs]` over the z-block axes, one matrix per nonlinear
    /// primary.
    fn q_matrices(&self, dirs: &[&ZetaDirection]) -> [Array2<f64>; 3] {
        let set = every(dirs);
        let products = [ENTRY, EXIT].map(|side| side_product(dirs, side, set));
        let width = ZETA_GAMMA + self.gamma_width;
        let [mut q0, mut q1, mut qd1] = [(); 3].map(|()| Array2::<f64>::zeros((width, width)));
        let fill = |matrix: &mut Array2<f64>, a: usize, b: usize, value: f64| {
            matrix[[a, b]] = value;
            matrix[[b, a]] = value;
        };
        fill(&mut q0, ZETA_H0, ZETA_H0, self.moved_m(dirs, ENTRY, 2, set));
        let exit_curvature = self.moved_m(dirs, EXIT, 2, set);
        fill(&mut q1, ZETA_H1, ZETA_H1, exit_curvature);
        fill(&mut qd1, ZETA_H1, ZETA_H1, self.moved_rate(dirs, 3));
        fill(&mut qd1, ZETA_H1, ZETA_DR, exit_curvature);
        for l in 0..self.gamma_width {
            let gamma = ZETA_GAMMA + l;
            let [entry, exit] =
                [ENTRY, EXIT].map(|side| self.sides[side].basis[dirs.len() + 1][l] * products[side]);
            fill(&mut q0, ZETA_H0, gamma, entry);
            fill(&mut q1, ZETA_H1, gamma, exit);
            fill(&mut qd1, ZETA_DR, gamma, exit);
            fill(&mut qd1, ZETA_H1, gamma, self.moved_rate_basis(dirs, 2, l));
        }
        [q0, q1, qd1]
    }

    /// `q₀`, `q₁` and `q̇₁` along the motion `moved` of ζ, against `weight`.
    fn traced(&self, weight: &Array2<f64>, moved: &[Pairs]) -> [TracedMarginal; 3] {
        let gammas = || (0..self.gamma_width).map(|l| (l, ZETA_GAMMA + l));
        let powers = [ENTRY, EXIT].map(|side| moved[side].powers());
        // `B⁽ᵏ⁾_l(h)` and `m_k` there.
        let basis = |side: usize, k: usize, l: usize| {
            let term = |sum: Pairs, j: usize| {
                sum + powers[side][j].scale(self.sides[side].basis[k + j][l])
            };
            (0..3).fold(Pairs::ZERO, term)
        };
        let m = |side: usize, k: usize| {
            let held = |order: usize| {
                gammas().fold(Pairs::constant(self.sides[side].m[order]), |sum, (l, gamma)| {
                    sum + moved[gamma].scale(self.sides[side].basis[order][l])
                })
            };
            (0..3).fold(Pairs::ZERO, |sum, j| sum + held(k + j) * powers[side][j])
        };
        let marginal = |side: usize| {
            let mut gradient = vec![(side, m(side, 1))];
            let mut trace = m(side, 2).scale(weight[[side, side]]);
            for (l, gamma) in gammas() {
                gradient.push((gamma, basis(side, 0, l)));
                trace = trace + basis(side, 1, l).scale(2.0 * weight[[side, gamma]]);
            }
            // `m₁` carries the identity, so `m₀` along the motion holds that of `h` too.
            let value = Pairs::constant(self.sides[side].h) + m(side, 0);
            TracedMarginal::new(weight, value, gradient, trace)
        };
        let dr = Pairs::constant(self.dr) + moved[ZETA_DR];
        let [m1, m2, m3] = [1, 2, 3].map(|k| m(EXIT, k));
        let mut gradient = vec![(ZETA_H1, m2 * dr), (ZETA_DR, m1)];
        let mut trace = (m3 * dr).scale(weight[[ZETA_H1, ZETA_H1]])
            + m2.scale(2.0 * weight[[ZETA_H1, ZETA_DR]]);
        for (l, gamma) in gammas() {
            let (first, second) = (basis(EXIT, 1, l), basis(EXIT, 2, l));
            gradient.push((gamma, first * dr));
            trace = trace
                + (second * dr).scale(2.0 * weight[[ZETA_H1, gamma]])
                + first.scale(2.0 * weight[[ZETA_DR, gamma]]);
        }
        let rate = TracedMarginal::new(weight, m1 * dr, gradient, trace);
        [marginal(ENTRY), marginal(EXIT), rate]
    }
}

/// The sparse ζ image of one coefficient axis. A base time column reaches the entry, exit
/// and derivative indices, which is the most entries any axis has.
#[derive(Clone, Copy, Default)]
struct ZetaImage {
    len: usize,
    entries: [(usize, f64); 3],
}

impl ZetaImage {
    fn push(&mut self, zeta: usize, weight: f64) {
        if weight != 0.0 {
            self.entries[self.len] = (zeta, weight);
            self.len += 1;
        }
    }

    fn entries(&self) -> &[(usize, f64)] {
        &self.entries[..self.len]
    }
}

/// Where the primaries sit in ζ: the nonlinear primaries are the rows of `Ĵ = ∂G/∂ζ` over the z
/// block, and each linear primary is one ζ coordinate after it.
struct ZetaLayout {
    /// Primary indices of `q₀`, `q₁` and `q̇₁`.
    q: [usize; 3],
    /// The primary index of every ζ coordinate after the z block.
    linear: Vec<usize>,
    z_width: usize,
    width: usize,
    primaries: usize,
}

impl ZetaLayout {
    fn nonlinear_block(&self, m: &Array2<f64>) -> Array2<f64> {
        Array2::from_shape_fn((3, 3), |(i, j)| m[[self.q[i], self.q[j]]])
    }

    fn linear_axes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.linear.iter().enumerate().map(|(position, &k)| (k, self.z_width + position))
    }

    /// `Ĵ·ζ`.
    fn primary_image(&self, jq: &Array2<f64>, zeta: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.primaries);
        let z = zeta.slice(s![..self.z_width]);
        for (row, &k) in self.q.iter().enumerate() {
            out[k] = jq.row(row).dot(&z);
        }
        for (k, index) in self.linear_axes() {
            out[k] = zeta[index];
        }
        out
    }

    /// A nonlinear-primary vector on its primary indices.
    fn on_primaries(&self, values: [f64; 3]) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.primaries);
        for (row, &k) in self.q.iter().enumerate() {
            out[k] = values[row];
        }
        out
    }

    /// `Φ += Σ_q c_q·K_q` over the z block.
    fn add_curvature(
        &self,
        phi: &mut Array2<f64>,
        coefficients: &Array1<f64>,
        matrices: &[Array2<f64>; 3],
    ) {
        let mut block = phi.slice_mut(s![..self.z_width, ..self.z_width]);
        for (row, &k) in self.q.iter().enumerate() {
            if coefficients[k] != 0.0 {
                block.scaled_add(coefficients[k], &matrices[row]);
            }
        }
    }

    /// `Φ += Ĵᵀ M Ĵ`.
    fn add_full_sandwich(&self, phi: &mut Array2<f64>, jq: &Array2<f64>, m: &Array2<f64>) {
        let zz = jq.t().dot(&self.nonlinear_block(m).dot(jq));
        phi.slice_mut(s![..self.z_width, ..self.z_width]).scaled_add(1.0, &zz);
        self.add_linear_crosses(phi, jq, m);
        for (k, zeta) in self.linear_axes() {
            for (l, other) in self.linear_axes() {
                phi[[zeta, other]] += m[[k, l]];
            }
        }
    }

    /// `Φ += Xᵀ M Ĵ + (Xᵀ M Ĵ)ᵀ` for nonlinear rows `X` over the z block.
    fn add_half_sandwich(
        &self,
        phi: &mut Array2<f64>,
        x: &Array2<f64>,
        m: &Array2<f64>,
        jq: &Array2<f64>,
    ) {
        self.add_row_sandwich(phi, x, m, jq);
        self.add_linear_crosses(phi, x, m);
    }

    /// `Φ += Xᵀ M Y + (Xᵀ M Y)ᵀ` for nonlinear rows `X` and `Y` over the z block.
    fn add_row_sandwich(&self, phi: &mut Array2<f64>, x: &Array2<f64>, m: &Array2<f64>, y: &Array2<f64>) {
        let zz = x.t().dot(&self.nonlinear_block(m).dot(y));
        let mut block = phi.slice_mut(s![..self.z_width, ..self.z_width]);
        block += &zz;
        block += &zz.t();
    }

    /// `Xᵀ M` between the z block and the linear coordinates, with its transpose.
    fn add_linear_crosses(&self, phi: &mut Array2<f64>, x: &Array2<f64>, m: &Array2<f64>) {
        for (k, zeta) in self.linear_axes() {
            let mut column = Array1::<f64>::zeros(self.z_width);
            for (row, &qk) in self.q.iter().enumerate() {
                column.scaled_add(m[[qk, k]], &x.row(row));
            }
            phi.slice_mut(s![..self.z_width, zeta]).scaled_add(1.0, &column);
            phi.slice_mut(s![zeta, ..self.z_width]).scaled_add(1.0, &column);
        }
    }
}

/// `Ã·direction` for the column images `images`.
fn zeta_image_of(images: &[ZetaImage], direction: &Array1<f64>, width: usize) -> Array1<f64> {
    let mut zeta = Array1::<f64>::zeros(width);
    for (image, &value) in images.iter().zip(direction) {
        for &(index, weight) in image.entries() {
            zeta[index] += weight * value;
        }
    }
    zeta
}

/// `Σ_k w_k·axes[k]` over the primary axes.
fn combine_axes(axes: &[Array2<f64>], weights: &Array1<f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((weights.len(), weights.len()));
    for (axis, &weight) in axes.iter().zip(weights) {
        if weight != 0.0 {
            out.scaled_add(weight, axis);
        }
    }
    out
}

pub(crate) fn unit_vectors(dimension: usize) -> impl Iterator<Item = Array1<f64>> {
    (0..dimension).map(move |axis| {
        let mut unit = Array1::<f64>::zeros(dimension);
        unit[axis] = 1.0;
        unit
    })
}

/// `out += Lᵀ v` for one row, where column `c` of `L` is `images[c]`.
fn add_pulled_back(images: &[ZetaImage], values: &Array1<f64>, out: &mut Array1<f64>) {
    for (c, image) in images.iter().enumerate() {
        for &(zeta, weight) in image.entries() {
            out[c] += weight * values[zeta];
        }
    }
}

/// `acc += Lᵀ Φ R` for one row, where column `c` of `L` is `left[c]` and column `c` of `R`
/// is `right[c]`; `scratch` holds `Φ R`. An axis that leaves `Ã` fixed has no images, and adds
/// nothing.
fn add_zeta_sandwich(
    phi: &Array2<f64>,
    left: &[ZetaImage],
    right: &[ZetaImage],
    scratch: &mut Array2<f64>,
    acc: &mut Array2<f64>,
) {
    if left.is_empty() || right.is_empty() {
        return;
    }
    scratch.fill(0.0);
    for (c, image) in right.iter().enumerate() {
        let mut column = scratch.column_mut(c);
        for &(zeta, weight) in image.entries() {
            column.scaled_add(weight, &phi.column(zeta));
        }
    }
    for (c, image) in left.iter().enumerate() {
        let mut row = acc.row_mut(c);
        for &(zeta, weight) in image.entries() {
            row.scaled_add(weight, &scratch.row(zeta));
        }
    }
}

/// `acc += Lᵀ Φ R + Rᵀ Φ L` for a symmetric `Φ`.
fn add_symmetrized(
    phi: &Array2<f64>,
    left: &[ZetaImage],
    right: &[ZetaImage],
    scratch: &mut Array2<f64>,
    acc: &mut Array2<f64>,
) {
    add_zeta_sandwich(phi, left, right, scratch, acc);
    add_zeta_sandwich(phi, right, left, scratch, acc);
}

/// Per-ζ-axis derivatives with the images that combine them into one coefficient axis.
type SweepPart<'t> = (&'t [Array2<f64>], &'t [ZetaImage]);

/// `Φ = Σ_parts Σ_{(ζ, w)∈image[c]} w·Φ_ζ`, or `false` where coefficient `c` reaches none.
fn combine_sweep(parts: &[SweepPart<'_>], c: usize, phi: &mut Array2<f64>) -> bool {
    phi.fill(0.0);
    let mut reached = false;
    for (axes, images) in parts {
        for &(zeta, weight) in images.get(c).map_or(&[][..], ZetaImage::entries) {
            phi.scaled_add(weight, &axes[zeta]);
            reached = true;
        }
    }
    reached
}

/// One row's coordinates: its index geometry, the ζ image `Ã` of every coefficient axis, and the
/// first and second derivatives of `G` over the z block.
pub(crate) struct ZetaRow<'f> {
    layout: &'f ZetaLayout,
    geometry: IndexGeometry,
    images: Vec<ZetaImage>,
    jq: Array2<f64>,
    k0: [Array2<f64>; 3],
}

impl ZetaRow<'_> {
    pub(crate) fn q_values(&self) -> SurvivalMarginalSlopeDynamicRowValues {
        let [entry, exit] = &self.geometry.sides;
        SurvivalMarginalSlopeDynamicRowValues {
            q0: entry.h + entry.m[0],
            q1: exit.h + exit.m[0],
            qd1: exit.m[1] * self.geometry.dr,
        }
    }

    /// The derivative of every primary in every coefficient.
    pub(crate) fn primary_jacobian(&self) -> Array2<f64> {
        let layout = self.layout;
        let mut out = Array2::<f64>::zeros((layout.primaries, self.images.len()));
        for (c, image) in self.images.iter().enumerate() {
            for &(zeta, weight) in image.entries() {
                if zeta < layout.z_width {
                    for (row, &k) in layout.q.iter().enumerate() {
                        out[[k, c]] += weight * self.jq[[row, zeta]];
                    }
                } else {
                    out[[layout.linear[zeta - layout.z_width], c]] += weight;
                }
            }
        }
        out
    }

    /// `∇_ζ(ℓ∘G) = Ĵᵀ∇ℓ`.
    fn order_one(&self, gradient: &Array1<f64>) -> Array1<f64> {
        let layout = self.layout;
        let mut out = Array1::<f64>::zeros(layout.width);
        for (row, &k) in layout.q.iter().enumerate() {
            out.slice_mut(s![..layout.z_width])
                .scaled_add(gradient[k], &self.jq.row(row));
        }
        for (k, zeta) in layout.linear_axes() {
            out[zeta] = gradient[k];
        }
        out
    }

    /// `∇²_ζ(ℓ∘G) = Ĵᵀ∇²ℓĴ + Σ_q ∂_qℓ·D²q`.
    fn order_two(&self, gradient: &Array1<f64>, hessian: &Array2<f64>) -> Array2<f64> {
        let mut phi = Array2::<f64>::zeros((self.layout.width, self.layout.width));
        self.layout.add_full_sandwich(&mut phi, &self.jq, hessian);
        self.layout.add_curvature(&mut phi, gradient, &self.k0);
        phi
    }

    /// The motion `x` of ζ, with `h = ∇²f·Ĵx` and `t = ∇³f[Ĵx]` of a row function `f` and `j = Ĵx`.
    fn along(&self, x: &Array1<f64>, h: Array1<f64>, t: Array2<f64>, j: Array1<f64>) -> Along {
        let direction = self.geometry.direction(x.slice(s![..self.layout.z_width]));
        Along {
            rows: self.geometry.q_rows(&[&direction]),
            curvature: self.geometry.q_matrices(&[&direction]),
            direction,
            j,
            h,
            t,
        }
    }

    /// `∇³_ζ(f∘G)[x]` of a row function `f` with the primary gradient and Hessian given.
    fn order_three(&self, gradient: &Array1<f64>, hessian: &Array2<f64>, x: &Along) -> Array2<f64> {
        let layout = self.layout;
        let mut phi = Array2::<f64>::zeros((layout.width, layout.width));
        layout.add_curvature(&mut phi, &x.h, &self.k0);
        layout.add_curvature(&mut phi, gradient, &x.curvature);
        layout.add_full_sandwich(&mut phi, &self.jq, &x.t);
        layout.add_half_sandwich(&mut phi, &x.rows, hessian, &self.jq);
        phi
    }

    /// `score -= ∂_β` of a row function with the primary gradient `gradient`.
    pub(crate) fn subtract_score(&self, gradient: &Array1<f64>, score: &mut Array1<f64>) {
        add_pulled_back(&self.images, &-self.order_one(gradient), score);
    }

    /// Adds to `sum` the value, coefficient score and coefficient Hessian of a row function with
    /// the primary value, gradient and Hessian `terms`.
    fn add_terms(
        &self,
        (value, gradient, hessian): &JointTerms,
        scratch: &mut Array2<f64>,
        sum: &mut JointTerms,
    ) {
        sum.0 += value;
        add_pulled_back(&self.images, &self.order_one(gradient), &mut sum.1);
        let phi = self.order_two(gradient, hessian);
        add_zeta_sandwich(&phi, &self.images, &self.images, scratch, &mut sum.2);
    }
}

/// What the ℓ contractions read: the derivatives of a flexible row, or the rigid program at its
/// resolved primary point (gam#3304).
enum RowProgram<'f> {
    Flex(FlexRow),
    Rigid {
        inputs: RigidRowInputs<'f>,
        primaries: Vec<f64>,
    },
}

/// `primaries` in the frame of width `P` it was resolved in.
fn rigid_frame_point<const P: usize>(primaries: &[f64]) -> Result<[f64; P], String> {
    <[f64; P]>::try_from(primaries).map_err(|_| {
        format!(
            "rigid row point holds {} primaries, but its slope frame has {P}",
            primaries.len()
        )
    })
}

/// One row's coordinates with its ℓ derivatives.
struct RowCalculus<'f> {
    family: &'f SurvivalMarginalSlopeFamily,
    zeta: ZetaRow<'f>,
    gradient: Array1<f64>,
    hessian: Array2<f64>,
    /// `∇³ℓ[e_k]` for every primary axis `k`. A flexible row leaves it empty until a sweep over
    /// every axis forms it, and contracts its own tensor before.
    third: Vec<Array2<f64>>,
    program: RowProgram<'f>,
}

/// One ζ direction `x` with what every order along it reads.
struct Along {
    direction: ZetaDirection,
    /// `Ĵx`.
    j: Array1<f64>,
    /// `D²G[·, x]`.
    rows: Array2<f64>,
    /// `D³G[·, ·, x]`.
    curvature: [Array2<f64>; 3],
    /// `∇²ℓ·Ĵx`.
    h: Array1<f64>,
    /// `∇³ℓ[Ĵx]`.
    t: Array2<f64>,
}

/// What every order along two ζ directions `x` and `y` reads beside each one's own [`Along`].
struct Pair {
    /// `D²G[x, y]`.
    g: Array1<f64>,
    /// `D³G[·, x, y]`.
    rows: Array2<f64>,
    /// `D⁴G[·, ·, x, y]`.
    curvature: [Array2<f64>; 3],
    /// `∇³ℓ[Ĵx]Ĵy + ∇²ℓ·D²G[x, y]`.
    c: Array1<f64>,
    /// `∇⁴ℓ[Ĵx, Ĵy] + ∇³ℓ[D²G[x, y]]`.
    m: Array2<f64>,
}

impl RowCalculus<'_> {
    /// `∇³ℓ[direction]` for each of `directions`, from one pass over a flexible row's nodes.
    fn thirds(&self, directions: &[&Array1<f64>]) -> Vec<Array2<f64>> {
        match &self.program {
            RowProgram::Flex(row) if self.third.is_empty() => row.thirds(directions),
            _ => directions.iter().map(|direction| combine_axes(&self.third, direction)).collect(),
        }
    }

    /// `∇⁴ℓ[u, v]`.
    fn fourth(&self, u: &Array1<f64>, v: &Array1<f64>) -> Result<Array2<f64>, String> {
        let family = self.family;
        match &self.program {
            RowProgram::Flex(row) => Ok(row.fourth(u, v)),
            RowProgram::Rigid { inputs, primaries } => in_slope_frame!(family, P, Frame, {
                let primaries = rigid_frame_point::<P>(primaries)?;
                let fourth = rigid_row_derivative::<P, Frame>(4, &primaries, inputs)?;
                let along_u = fourth.contract(&primary_direction(u.view())?);
                Ok(primary_matrix(along_u.contract(&primary_direction(v.view())?).matrix()))
            }),
        }
    }

    /// `∇⁴ℓ[u, e_k]` for every primary axis `k`.
    fn fourth_axes(&self, u: &Array1<f64>) -> Result<Vec<Array2<f64>>, String> {
        let family = self.family;
        match &self.program {
            RowProgram::Flex(row) => Ok(row.fourth_axes(u)),
            RowProgram::Rigid { inputs, primaries } => in_slope_frame!(family, P, Frame, {
                let primaries = rigid_frame_point::<P>(primaries)?;
                let fourth = rigid_row_derivative::<P, Frame>(4, &primaries, inputs)?;
                let axes = fourth.contract(&primary_direction(u.view())?).tensor();
                Ok(axes.into_iter().map(primary_matrix).collect())
            }),
        }
    }

    /// `∇⁵ℓ[u, v, e_k]` for every primary axis `k`.
    fn fifth_axes(&self, u: &Array1<f64>, v: &Array1<f64>) -> Result<Vec<Array2<f64>>, String> {
        let family = self.family;
        match &self.program {
            RowProgram::Flex(row) => Ok(row.fifth_axes(u, v)),
            RowProgram::Rigid { inputs, primaries } => in_slope_frame!(family, P, Frame, {
                let primaries = rigid_frame_point::<P>(primaries)?;
                let fifth = rigid_row_derivative::<P, Frame>(5, &primaries, inputs)?;
                let along_u = fifth.contract(&primary_direction(u.view())?);
                let axes = along_u.contract(&primary_direction(v.view())?).tensor();
                Ok(axes.into_iter().map(primary_matrix).collect())
            }),
        }
    }

    /// Every direction of `xs` with what the orders along it read.
    fn along(&self, xs: &[&Array1<f64>]) -> Vec<Along> {
        let ZetaRow { layout, jq, .. } = &self.zeta;
        let images: Vec<_> = xs.iter().map(|x| layout.primary_image(jq, x)).collect();
        let thirds = self.thirds(&images.iter().collect::<Vec<_>>());
        xs.iter()
            .zip(images)
            .zip(thirds)
            .map(|((x, j), t)| self.zeta.along(x, self.hessian.dot(&j), t, j))
            .collect()
    }

    /// The pair of `u` and `v`, whose `∇⁴ℓ[Ĵu, Ĵv]` is `fourth`.
    fn pair(&self, u: &Along, v: &Along, fourth: Array2<f64>) -> Pair {
        let ZetaRow { layout, geometry, .. } = &self.zeta;
        let directions = [&u.direction, &v.direction];
        let g = layout.on_primaries(geometry.q_derivative(&directions));
        let (mut c, mut m) = (u.t.dot(&v.j), fourth);
        if g.iter().any(|value| *value != 0.0) {
            c += &self.hessian.dot(&g);
            m += &self.thirds(&[&g])[0];
        }
        Pair {
            rows: geometry.q_rows(&directions),
            curvature: geometry.q_matrices(&directions),
            g,
            c,
            m,
        }
    }

    /// `∇³_ζ(ℓ∘G)[x]`.
    fn order_three(&self, x: &Along) -> Array2<f64> {
        self.zeta.order_three(&self.gradient, &self.hessian, x)
    }

    /// `∇⁴_ζ(ℓ∘G)[u, v]`.
    fn order_four(&self, u: &Along, v: &Along, uv: &Pair) -> Array2<f64> {
        let ZetaRow { layout, jq, k0, .. } = &self.zeta;
        let mut phi = Array2::<f64>::zeros((layout.width, layout.width));
        layout.add_curvature(&mut phi, &uv.c, k0);
        layout.add_curvature(&mut phi, &v.h, &u.curvature);
        layout.add_curvature(&mut phi, &u.h, &v.curvature);
        layout.add_curvature(&mut phi, &self.gradient, &uv.curvature);
        layout.add_full_sandwich(&mut phi, jq, &uv.m);
        layout.add_half_sandwich(&mut phi, &u.rows, &v.t, jq);
        layout.add_half_sandwich(&mut phi, &v.rows, &u.t, jq);
        layout.add_half_sandwich(&mut phi, &uv.rows, &self.hessian, jq);
        layout.add_row_sandwich(&mut phi, &u.rows, &self.hessian, &v.rows);
        phi
    }

    /// `∇⁵_ζ(ℓ∘G)[u, v, z]`, where `separated` maps `D³G[u, v, z]` to the ℓ contraction of the
    /// partitions that keep both free axes out of every direction's block.
    fn order_five(
        &self,
        [u, v, z]: [&Along; 3],
        [uv, uz, vz]: [&Pair; 3],
        separated: impl FnOnce(&Array1<f64>) -> Array2<f64>,
    ) -> Array2<f64> {
        let ZetaRow { layout, geometry, jq, k0, .. } = &self.zeta;
        let hessian = &self.hessian;
        let directions = [&u.direction, &v.direction, &z.direction];
        let g = layout.on_primaries(geometry.q_derivative(&directions));
        let mut phi = Array2::<f64>::zeros((layout.width, layout.width));
        let c = uv.m.dot(&z.j) + v.t.dot(&uz.g) + u.t.dot(&vz.g) + hessian.dot(&g);
        layout.add_curvature(&mut phi, &c, k0);
        layout.add_curvature(&mut phi, &self.gradient, &geometry.q_matrices(&directions));
        layout.add_full_sandwich(&mut phi, jq, &separated(&g));
        layout.add_half_sandwich(&mut phi, &geometry.q_rows(&directions), hessian, jq);
        for (one, other) in [(u, vz), (v, uz), (z, uv)] {
            layout.add_curvature(&mut phi, &other.c, &one.curvature);
            layout.add_curvature(&mut phi, &one.h, &other.curvature);
            layout.add_half_sandwich(&mut phi, &one.rows, &other.m, jq);
            layout.add_half_sandwich(&mut phi, &other.rows, &one.t, jq);
            layout.add_row_sandwich(&mut phi, &other.rows, hessian, &one.rows);
        }
        layout.add_row_sandwich(&mut phi, &u.rows, &z.t, &v.rows);
        layout.add_row_sandwich(&mut phi, &u.rows, &v.t, &z.rows);
        layout.add_row_sandwich(&mut phi, &v.rows, &u.t, &z.rows);
        phi
    }
}

/// One row's calculus with its derivatives along every ζ axis, which the sweeps over every
/// coefficient axis combine.
struct RowSweep<'f> {
    calculus: RowCalculus<'f>,
    axes: Vec<Along>,
}

/// One ζ direction `x` with its pairs with every ζ axis.
struct SweptAlong {
    along: Along,
    /// `∇⁴ℓ[Ĵx, e_k]` for every primary axis `k`.
    fourth: Vec<Array2<f64>>,
    pairs: Vec<Pair>,
}

impl<'f> RowSweep<'f> {
    fn new(mut calculus: RowCalculus<'f>) -> Self {
        if let RowProgram::Flex(row) = &calculus.program {
            calculus.third = row.third_axes();
        }
        let axes: Vec<_> = unit_vectors(calculus.zeta.layout.width).collect();
        let axes = calculus.along(&axes.iter().collect::<Vec<_>>());
        Self { calculus, axes }
    }

    fn along(&self, x: &Array1<f64>) -> Result<SweptAlong, String> {
        let along = self.calculus.along(&[x]).remove(0);
        let fourth = self.calculus.fourth_axes(&along.j)?;
        let pairs = self
            .axes
            .iter()
            .map(|axis| self.calculus.pair(&along, axis, combine_axes(&fourth, &axis.j)))
            .collect();
        Ok(SweptAlong { along, fourth, pairs })
    }

    /// `∇³_ζ(ℓ∘G)[e_ζ]` for every ζ axis.
    fn order_three_axes(&self) -> Vec<Array2<f64>> {
        self.axes.iter().map(|axis| self.calculus.order_three(axis)).collect()
    }

    /// `∇⁴_ζ(ℓ∘G)[u, e_ζ]` for every ζ axis.
    fn order_four_axes(&self, u: &SweptAlong) -> Vec<Array2<f64>> {
        self.axes
            .iter()
            .zip(&u.pairs)
            .map(|(axis, pair)| self.calculus.order_four(&u.along, axis, pair))
            .collect()
    }

    /// `∇⁵_ζ(ℓ∘G)[u, v, e_ζ]` for every ζ axis.
    fn order_five_axes(&self, u: &SweptAlong, v: &SweptAlong) -> Result<Vec<Array2<f64>>, String> {
        let calculus = &self.calculus;
        let uv = calculus.pair(&u.along, &v.along, combine_axes(&u.fourth, &v.along.j));
        let mut fifth = calculus.fifth_axes(&u.along.j, &v.along.j)?;
        if uv.g.iter().any(|value| *value != 0.0) {
            for (axis, fourth) in fifth.iter_mut().zip(calculus.fourth_axes(&uv.g)?) {
                *axis += &fourth;
            }
        }
        Ok(self
            .axes
            .iter()
            .zip(u.pairs.iter().zip(&v.pairs))
            .map(|(z, (uz, vz))| {
                calculus.order_five([&u.along, &v.along, z], [&uv, uz, vz], |g| {
                    combine_axes(&fifth, &z.j)
                        + combine_axes(&v.fourth, &uz.g)
                        + combine_axes(&u.fourth, &vz.g)
                        + combine_axes(&calculus.third, g)
                })
            })
            .collect())
    }
}

/// A sum over rows.
trait RowSum: Send {
    fn add(&mut self, other: Self);
}

impl RowSum for JointTerms {
    fn add(&mut self, (value, gradient, hessian): Self) {
        self.0 += value;
        self.1 += &gradient;
        self.2 += &hessian;
    }
}

impl<D: ndarray::Dimension> RowSum for ndarray::Array<f64, D> {
    fn add(&mut self, other: Self) {
        *self += &other;
    }
}

impl<T: RowSum> RowSum for Vec<T> {
    fn add(&mut self, other: Self) {
        for (total, part) in self.iter_mut().zip(other) {
            total.add(part);
        }
    }
}

/// An axis with the row map its motion reads.
enum Mover<'a> {
    Coefficients(&'a Array1<f64>),
    Design(usize, PsiDesignMap),
    BaselineChart(&'a SurvivalBaselineOffsetGeometry, usize),
}

/// The axes of one derivative, and the second design motion where two design hyperparameters move
/// one block.
struct Movers<'a> {
    axes: Vec<Mover<'a>>,
    design_pair: Option<Mover<'a>>,
}

/// One row's motion along an axis: of ζ at fixed coefficients, and of the coefficients' ζ images,
/// empty where the axis leaves them fixed.
struct Motion {
    w: Array1<f64>,
    images: Vec<ZetaImage>,
}

/// A family's composition at one coefficient state: its block ranges, where the primaries sit in ζ,
/// and the ζ coordinate of every linear coefficient.
pub(crate) struct RowComposition<'f> {
    family: &'f SurvivalMarginalSlopeFamily,
    states: &'f [ParameterBlockState],
    beta: Array1<f64>,
    wiggle: Option<(&'f Array1<f64>, usize)>,
    time_tail: std::ops::Range<usize>,
    slices: BlockSlices,
    primary: FlexPrimarySlices,
    /// `None` without a deviation.
    flex: Option<FlexRows<'f>>,
    layout: ZetaLayout,
}

/// The flat coefficient vector of `block_states`, in block order.
pub(crate) fn flat_beta(block_states: &[ParameterBlockState]) -> Result<Array1<f64>, String> {
    let views: Vec<ArrayView1<'_, f64>> = block_states.iter().map(|state| state.beta.view()).collect();
    ndarray::concatenate(Axis(0), &views).map_err(|error| error.to_string())
}

impl SurvivalMarginalSlopeFamily {
    /// Whether the joint Hessian and its coefficient derivatives run through [`RowComposition`]:
    /// flexible primaries or a time wiggle beside one score slope. The other single-slope frames
    /// have an affine map onto four or six primaries and run the row kernel.
    pub(crate) fn composed(&self) -> bool {
        !self.per_z_slope_active() && (self.flex_active() || self.flex_timewiggle_active())
    }

    pub(crate) fn row_composition<'f>(
        &'f self,
        states: &'f [ParameterBlockState],
    ) -> Result<RowComposition<'f>, String> {
        if self.per_z_slope_active() {
            return Err(
                "a per-score slope has one primary per score, which the survival marginal-slope \
                 row composition does not carry"
                    .to_string(),
            );
        }
        let flex = self.effective_flex_active(states)?;
        let slices = block_slices(self, states);
        let mut primary = flex_primary_slices(self);
        if !flex {
            primary.total = self.core_primary_dimension();
        }
        let wiggle = match (&self.time_wiggle_knots, self.time_wiggle_degree) {
            (Some(knots), Some(degree)) if self.flex_timewiggle_active() => Some((knots, degree)),
            _ => None,
        };
        let time_width = slices.time.len();
        let time_tail = if wiggle.is_some() {
            self.time_wiggle_range()
        } else {
            time_width..time_width
        };
        let q = [primary.q0, primary.q1, primary.qd1];
        let linear: Vec<usize> = (0..primary.total).filter(|k| !q.contains(k)).collect();
        let z_width = ZETA_GAMMA + time_tail.len();
        let layout = ZetaLayout {
            q,
            width: z_width + linear.len(),
            z_width,
            linear,
            primaries: primary.total,
        };
        Ok(RowComposition {
            family: self,
            states,
            beta: flat_beta(states)?,
            wiggle,
            time_tail,
            slices,
            primary,
            flex: self.flex_rows_at(states)?,
            layout,
        })
    }
}

impl<'f> RowComposition<'f> {
    /// The ζ coordinate that carries a design row of primary `primary`: the index of `q₀` or `q₁`,
    /// or the primary's own coordinate after the z block.
    fn zeta_of(&self, primary: usize) -> usize {
        match primary.checked_sub(self.layout.q.len()) {
            Some(linear) => self.layout.z_width + linear,
            None => primary,
        }
    }

    /// Row `row`'s coordinates, with the derivatives of `G` that a ζ derivative of order `order`
    /// reads.
    pub(crate) fn row(&self, row: usize, order: usize) -> Result<ZetaRow<'_>, String> {
        let family = self.family;
        let slices = &self.slices;
        let base = 0..self.time_tail.start;
        let design_row = |design: &DesignMatrix| -> Result<Array1<f64>, String> {
            let chunk = design
                .try_row_chunk(row..row + 1)
                .map_err(|error| format!("survival marginal-slope design row {row}: {error}"))?;
            Ok(chunk.row(0).to_owned())
        };
        let time_rows = [
            design_row(&family.design_entry)?,
            design_row(&family.design_exit)?,
            design_row(&family.design_derivative_exit)?,
        ];
        let marginal_row = design_row(&family.marginal_design)?;
        let beta_time = &self.states[0].beta;
        let beta_base = beta_time.slice(s![base.clone()]);
        let gamma = beta_time.slice(s![self.time_tail.clone()]);
        let [entry, exit, dr] = [ZETA_H0, ZETA_H1, ZETA_DR]
            .map(|index| time_rows[index].slice(s![base.clone()]).dot(&beta_base));
        let marginal = self.states[1].eta[row];
        let side = |h: f64| -> Result<Side, String> {
            let mut m = [0.0; WIGGLE_ORDERS];
            m[1] = 1.0;
            let mut basis = Vec::new();
            if let Some((knots, degree)) = self.wiggle {
                let seed = Array1::from_elem(1, h);
                for k in 0..order + 2 {
                    let values =
                        monotone_wiggle_basis_with_derivative_order(seed.view(), knots, degree, k)?
                            .row(0)
                            .to_owned();
                    m[k] += values.dot(&gamma);
                    basis.push(values);
                }
            }
            Ok(Side { h, basis, m })
        };
        let geometry = IndexGeometry {
            sides: [
                side(entry + family.offset_entry[row] + marginal)?,
                side(exit + family.offset_exit[row] + marginal)?,
            ],
            dr: dr + family.derivative_offset_exit[row],
            gamma_width: self.time_tail.len(),
        };

        let mut images = vec![ZetaImage::default(); slices.total];
        for (zeta, time_row) in time_rows.iter().enumerate() {
            for a in base.clone() {
                images[slices.time.start + a].push(zeta, time_row[a]);
            }
        }
        for (l, a) in self.time_tail.clone().enumerate() {
            images[slices.time.start + a].push(ZETA_GAMMA + l, 1.0);
        }
        self.load(&mut images, 1, PRIMARY_Q0, &marginal_row)?;
        self.load(&mut images, 1, PRIMARY_Q1, &marginal_row)?;
        for &(primary, design) in family.slope_layout.primary_channels().as_slice() {
            self.load(&mut images, 2, primary, &design_row(design)?)?;
        }
        for (primaries, coefficients) in flex_identity_block_pairs(&self.primary, slices) {
            for (k, c) in primaries.zip(coefficients) {
                images[c].push(self.zeta_of(k), 1.0);
            }
        }
        Ok(ZetaRow {
            jq: geometry.q_rows(&[]),
            k0: geometry.q_matrices(&[]),
            layout: &self.layout,
            geometry,
            images,
        })
    }

    /// Load the coefficients of the marginal block (1) or the slope block (2) onto `primary`
    /// through one design row.
    fn load(
        &self,
        images: &mut [ZetaImage],
        block: usize,
        primary: usize,
        design_row: &Array1<f64>,
    ) -> Result<(), String> {
        let range = if block == 1 { &self.slices.marginal } else { &self.slices.slope };
        if design_row.len() != range.len() {
            return Err(format!(
                "survival marginal-slope block {block} has {} coefficients, but its design row for \
                 primary {primary} has {} entries",
                range.len(),
                design_row.len()
            ));
        }
        let zeta = self.zeta_of(primary);
        for (c, &value) in range.clone().zip(design_row) {
            images[c].push(zeta, value);
        }
        Ok(())
    }

    /// The row's negative log-likelihood with its primary gradient and Hessian.
    pub(crate) fn primary_terms(&self, row: usize, zeta: &ZetaRow<'_>) -> Result<JointTerms, String> {
        if let Some(row) = self.flex_row(row, zeta)? {
            Ok((row.value(), row.gradient(), row.hessian()))
        } else {
            self.family
                .compute_row_primary_gradient_hessian_uncached(row, self.states)
        }
    }

    /// The flexible row `row` in its primaries, `None` without a deviation.
    fn flex_row(&self, row: usize, zeta: &ZetaRow<'_>) -> Result<Option<FlexRow>, String> {
        let Some(flex) = &self.flex else { return Ok(None) };
        let q = zeta.q_values();
        flex.at(row, [q.q0, q.q1, q.qd1], self.states[2].eta[row]).map(Some)
    }

    /// The flexible row `row` with the index its latent scores move, `None` without a deviation.
    pub(crate) fn flex_row_in_scores(
        &self,
        row: usize,
        zeta: &ZetaRow<'_>,
    ) -> Result<Option<FlexRowInScores<'_>>, String> {
        let Some(flex) = &self.flex else { return Ok(None) };
        let q = zeta.q_values();
        flex.in_scores(row, [q.q0, q.q1, q.qd1], self.states[2].eta[row]).map(Some)
    }

    /// Row `row`'s calculus for ζ derivatives through order `order`.
    fn calculus(&self, row: usize, order: usize) -> Result<RowCalculus<'_>, String> {
        let family = self.family;
        let zeta = self.row(row, order)?;
        let (gradient, hessian, third, program) = if let Some(row) = self.flex_row(row, &zeta)? {
            (row.gradient(), row.hessian(), Vec::new(), RowProgram::Flex(row))
        } else {
            let inputs =
                rigid_row_inputs(family, self.states, row, "survival marginal-slope composition")?;
            in_slope_frame!(family, P, Frame, {
                let primaries = rigid_row_kernel_primaries::<P, Frame>(family, self.states, row)?;
                let (_, gradient, hessian) = SurvivalMarginalSlopeFamily::rigid_gradient_hessian_at::<
                    P,
                    Frame,
                >(&primaries, &inputs)?;
                let third = rigid_row_derivative::<P, Frame>(3, &primaries, &inputs)?.tensor();
                let third = third.into_iter().map(primary_matrix).collect();
                let primaries = primaries.to_vec();
                (gradient, hessian, third, RowProgram::Rigid { inputs, primaries })
            })
        };
        Ok(RowCalculus {
            family,
            zeta,
            gradient,
            hessian,
            third,
            program,
        })
    }

    /// `Σ_row visit(row)`, in an order that depends on the row count alone. `visit` also gets a
    /// `Φ R` buffer for [`add_zeta_sandwich`].
    fn sum_rows<T: RowSum>(
        &self,
        zero: impl Fn() -> T + Sync,
        visit: impl Fn(usize, &mut Array2<f64>, &mut T) -> Result<(), String> + Sync,
    ) -> Result<T, String> {
        let sum = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.family.n,
            |range| -> Result<T, String> {
                let mut sum = zero();
                let mut scratch = Array2::<f64>::zeros((self.layout.width, self.slices.total));
                for row in range {
                    visit(row, &mut scratch, &mut sum)?;
                }
                Ok(sum)
            },
            |mut left, right| {
                left.add(right);
                Ok(left)
            },
        )?;
        Ok(sum.unwrap_or_else(zero))
    }

    fn zero_terms(&self) -> JointTerms {
        let p = self.slices.total;
        (0.0, Array1::zeros(p), Array2::zeros((p, p)))
    }

    /// The joint value, coefficient score and coefficient Hessian of a row function given by its
    /// primary value, gradient and Hessian.
    pub(crate) fn sum_primary_terms(
        &self,
        row_terms: impl Fn(usize, &ZetaRow<'_>) -> Result<JointTerms, String> + Sync,
    ) -> Result<JointTerms, String> {
        self.sum_rows(|| self.zero_terms(), |row, scratch, sum| {
            let zeta = self.row(row, 2)?;
            zeta.add_terms(&row_terms(row, &zeta)?, scratch, sum);
            Ok(())
        })
    }

    /// The derivative along `direction` of the joint Hessian of a row function `f`. `row_terms`
    /// gives the primary gradient and Hessian of `f` and `∇³f[·]` along the primary motion.
    pub(crate) fn sum_primary_drift(
        &self,
        direction: &Array1<f64>,
        row_terms: impl Fn(usize, &Array1<f64>) -> Result<(Array1<f64>, Array2<f64>, Array2<f64>), String>
        + Sync,
    ) -> Result<Array2<f64>, String> {
        let p = self.slices.total;
        self.sum_rows(|| Array2::zeros((p, p)), |row, scratch, sum| {
            let zeta = self.row(row, 3)?;
            let x = zeta_image_of(&zeta.images, direction, self.layout.width);
            let j = self.layout.primary_image(&zeta.jq, &x);
            let (gradient, hessian, third) = row_terms(row, &j)?;
            let along = zeta.along(&x, hessian.dot(&j), third, j);
            let phi = zeta.order_three(&gradient, &hessian, &along);
            add_zeta_sandwich(&phi, &zeta.images, &zeta.images, scratch, sum);
            Ok(())
        })
    }

    /// The log-likelihood, its coefficient gradient, and the coefficient Hessian of its negative.
    pub(crate) fn joint(&self) -> Result<JointTerms, String> {
        let (value, score, hessian) =
            self.sum_primary_terms(|row, zeta| self.primary_terms(row, zeta))?;
        Ok((-value, -score, hessian))
    }

    /// The coefficient score and Hessian of row `row`'s negative log-likelihood.
    pub(crate) fn row_score_hessian(&self, row: usize) -> Result<(Array1<f64>, Array2<f64>), String> {
        let zeta = self.row(row, 2)?;
        let mut terms = self.zero_terms();
        let mut scratch = Array2::<f64>::zeros((self.layout.width, self.slices.total));
        zeta.add_terms(&self.primary_terms(row, &zeta)?, &mut scratch, &mut terms);
        Ok((terms.1, terms.2))
    }

    /// The log-likelihood and its coefficient gradient.
    pub(crate) fn joint_gradient(&self) -> Result<(f64, Array1<f64>), String> {
        let family = self.family;
        let zero = || (0.0, Array1::<f64>::zeros(self.slices.total));
        let sum = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            family.n,
            |range| -> Result<_, String> {
                let (mut value, mut gradient) = zero();
                for row in range {
                    let zeta = self.row(row, 1)?;
                    let (nll, primary_gradient) = if let Some(row) = self.flex_row(row, &zeta)? {
                        (row.value(), row.gradient())
                    } else {
                        let (nll, gradient, _) =
                            family.compute_row_primary_gradient_hessian_uncached(row, self.states)?;
                        (nll, gradient)
                    };
                    value -= nll;
                    zeta.subtract_score(&primary_gradient, &mut gradient);
                }
                Ok((value, gradient))
            },
            |left, right| Ok((left.0 + right.0, left.1 + right.1)),
        )?;
        Ok(sum.unwrap_or_else(zero))
    }

    /// The row map of `axis`, or `None` where a design hyperparameter moves no block.
    fn mover(&self, axis: JointAxis<'f>) -> Result<Option<Mover<'f>>, String> {
        let family = self.family;
        Ok(match axis {
            JointAxis::Coefficients(direction) => {
                if direction.len() != self.slices.total {
                    return Err(format!(
                        "survival marginal-slope coefficient direction has {} entries for {} \
                         coefficients",
                        direction.len(),
                        self.slices.total
                    ));
                }
                Some(Mover::Coefficients(direction))
            }
            JointAxis::Psi(PsiAxis::Design { blocks, index }) => family
                .design_psi_map(blocks, index)?
                .map(|(block, map)| Mover::Design(block, map)),
            JointAxis::Psi(PsiAxis::BaselineChart(axis)) => {
                Some(Mover::BaselineChart(family.rigid_baseline_geometry()?, axis))
            }
        })
    }

    /// The row maps of the axes of one derivative, or `None` where a design hyperparameter moves no
    /// block.
    fn movers(&self, axes: &[JointAxis<'f>]) -> Result<Option<Movers<'f>>, String> {
        if let &[
            JointAxis::Psi(PsiAxis::Design { blocks, index }),
            JointAxis::Psi(PsiAxis::Design { index: other, .. }),
        ] = axes
        {
            let pair = self.family.design_psi_pair_maps(blocks, index, other)?;
            return Ok(pair.map(|(first, second, both)| Movers {
                axes: vec![Mover::Design(first.0, first.1), Mover::Design(second.0, second.1)],
                design_pair: both.map(|(block, map)| Mover::Design(block, map)),
            }));
        }
        let movers: Option<Vec<_>> =
            axes.iter().map(|&axis| self.mover(axis)).collect::<Result<_, _>>()?;
        Ok(movers.map(|axes| Movers { axes, design_pair: None }))
    }

    /// The baseline chart moves the entry index, the exit index and the raw derivative index
    /// through their offsets, and no other ζ coordinate.
    fn chart_motion(&self, [entry, exit, derivative_exit, _]: [f64; 4]) -> Motion {
        let mut w = Array1::<f64>::zeros(self.layout.width);
        w[ZETA_H0] = entry;
        w[ZETA_H1] = exit;
        w[ZETA_DR] = derivative_exit;
        Motion { w, images: Vec::new() }
    }

    fn motion(&self, mover: &Mover<'_>, row: usize, images: &[ZetaImage]) -> Result<Motion, String> {
        let width = self.layout.width;
        match mover {
            Mover::Coefficients(direction) => Ok(Motion {
                w: zeta_image_of(images, direction, width),
                images: Vec::new(),
            }),
            Mover::BaselineChart(geometry, axis) => Ok(self.chart_motion(
                SurvivalMarginalSlopeFamily::rigid_baseline_primary_first(geometry, row, *axis)?,
            )),
            Mover::Design(block, map) => {
                let mut images = vec![ZetaImage::default(); self.slices.total];
                for (primary, moved) in self.family.moved_design_rows(*block, map, row)? {
                    self.load(&mut images, *block, primary, &moved)?;
                }
                Ok(Motion {
                    w: zeta_image_of(&images, &self.beta, width),
                    images,
                })
            }
        }
    }

    /// Row `row`'s motion along every axis, and the second motion of a pair that has one.
    fn motions(
        &self,
        movers: &Movers<'_>,
        row: usize,
        images: &[ZetaImage],
    ) -> Result<(Vec<Motion>, Option<Motion>), String> {
        let motions = movers
            .axes
            .iter()
            .map(|mover| self.motion(mover, row, images))
            .collect::<Result<Vec<_>, _>>()?;
        let moved_along = |design: &Motion, direction: &Array1<f64>| Motion {
            w: zeta_image_of(&design.images, direction, self.layout.width),
            images: Vec::new(),
        };
        let second = match movers.axes.as_slice() {
            [Mover::BaselineChart(geometry, axis), Mover::BaselineChart(_, other)] => {
                Some(self.chart_motion(SurvivalMarginalSlopeFamily::rigid_baseline_primary_second(
                    geometry, row, *axis, *other,
                )?))
            }
            [Mover::Design(..), Mover::Coefficients(direction)] => {
                Some(moved_along(&motions[0], direction))
            }
            [Mover::Coefficients(direction), Mover::Design(..)] => {
                Some(moved_along(&motions[1], direction))
            }
            _ => movers
                .design_pair
                .as_ref()
                .map(|mover| self.motion(mover, row, images))
                .transpose()?,
        };
        Ok((motions, second))
    }

    /// The derivatives of the joint negative log-likelihood, its score and its Hessian along each of
    /// `axes`, `∇·w`, `Ã_xᵀ∇ + Ãᵀ∇²w` and `Ãᵀ∇³[w]Ã + Ã_xᵀ∇²Ã + Ãᵀ∇²Ã_x` per row, or `None` where a
    /// design hyperparameter moves no block.
    pub(crate) fn terms(&self, axes: &[JointAxis<'f>]) -> Result<Option<Vec<JointTerms>>, String> {
        let movers: Option<Vec<_>> =
            axes.iter().map(|&axis| self.mover(axis)).collect::<Result<_, _>>()?;
        let Some(movers) = movers else {
            return Ok(None);
        };
        let zero = || movers.iter().map(|_| self.zero_terms()).collect::<Vec<_>>();
        self.sum_rows(zero, |row, scratch, sums| {
            let calculus = self.calculus(row, 3)?;
            let images = &calculus.zeta.images;
            let first = calculus.zeta.order_one(&calculus.gradient);
            let second = calculus.zeta.order_two(&calculus.gradient, &calculus.hessian);
            let motions = movers
                .iter()
                .map(|mover| self.motion(mover, row, images))
                .collect::<Result<Vec<_>, _>>()?;
            let along = calculus.along(&motions.iter().map(|motion| &motion.w).collect::<Vec<_>>());
            for ((motion, along), sum) in motions.iter().zip(&along).zip(sums) {
                let third = calculus.order_three(along);
                sum.0 += first.dot(&motion.w);
                add_pulled_back(&motion.images, &first, &mut sum.1);
                add_pulled_back(images, &second.dot(&motion.w), &mut sum.1);
                add_zeta_sandwich(&third, images, images, scratch, &mut sum.2);
                add_symmetrized(&second, &motion.images, images, scratch, &mut sum.2);
            }
            Ok(())
        })
        .map(Some)
    }

    /// [`Self::terms`] along one axis.
    pub(crate) fn axis_terms(&self, axis: JointAxis<'f>) -> Result<Option<JointTerms>, String> {
        Ok(self.terms(&[axis])?.and_then(|mut terms| terms.pop()))
    }

    /// `tr(Fᵀ·(D_βH[uᵢ] + D²_βH[d_a, d_b])·F)` for each `i`, with `uᵢ` the `i`-th column of
    /// `second_modes`, `(a, b) = pairs[i]` and `d_a` the `a`-th column of `directions`. A row reads
    /// them all against the one matrix `(ÃF)(ÃF)ᵀ`.
    pub(crate) fn second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Array1<f64>, String> {
        self.sum_rows(|| Array1::zeros(pairs.len()), |row, _, sums| {
            let calculus = self.calculus(row, 4)?;
            let zeta = &calculus.zeta;
            let image = |columns: &Array2<f64>| {
                let mut out = Array2::<f64>::zeros((self.layout.width, columns.ncols()));
                for (image, values) in zeta.images.iter().zip(columns.rows()) {
                    for &(index, entry) in image.entries() {
                        out.row_mut(index).scaled_add(entry, &values);
                    }
                }
                out
            };
            let loads = image(factor);
            let against = loads.dot(&loads.t());
            let (modes, moves) = (image(second_modes), image(directions));
            match &calculus.program {
                RowProgram::Flex(flex) => {
                    for (block, pairs) in pairs.chunks(LANES).enumerate() {
                        let first = block * LANES;
                        let mut moved = vec![Pairs::ZERO; self.layout.width];
                        for (index, moved) in moved.iter_mut().enumerate() {
                            for (lane, &(a, b)) in pairs.iter().enumerate() {
                                let mode = modes[[index, first + lane]];
                                moved.set_lane(lane, [moves[[index, a]], moves[[index, b]], mode]);
                            }
                        }
                        let slope = self.zeta_of(self.primary.g);
                        let frame = TraceFrame { weight: &against, moved: &moved, slope };
                        let traces = flex.traces(&frame, &zeta.geometry.traced(&against, &moved));
                        for (lane, trace) in traces.iter().enumerate().take(pairs.len()) {
                            sums[first + lane] += trace;
                        }
                    }
                }
                RowProgram::Rigid { .. } => {
                    let along = |columns: &Array2<f64>| {
                        let columns: Vec<_> = columns.columns().into_iter().map(|x| x.to_owned()).collect();
                        calculus.along(&columns.iter().collect::<Vec<_>>())
                    };
                    let (modes, moves) = (along(&modes), along(&moves));
                    for ((sum, mode), &(a, b)) in sums.iter_mut().zip(&modes).zip(pairs) {
                        let (x, y) = (&moves[a], &moves[b]);
                        let pair = calculus.pair(x, y, calculus.fourth(&x.j, &y.j)?);
                        let phi = calculus.order_four(x, y, &pair) + calculus.order_three(mode);
                        *sum += (&phi * &against).sum();
                    }
                }
            }
            Ok(())
        })
    }

    /// The second derivative of the joint negative log-likelihood, its score and its Hessian along
    /// a pair of axes, or `None` where a design hyperparameter moves no block. A row contributes
    /// `∇·w_xy + w_xᵀ∇²w_y`, `Ã_xyᵀ∇ + Ã_xᵀ∇²w_y + Ã_yᵀ∇²w_x + Ãᵀ(∇³[w_x]w_y + ∇²w_xy)` and
    /// `Ãᵀ(∇⁴[w_x, w_y] + ∇³[w_xy])Ã`, plus `Ã_xᵀ∇³[w_y]Ã`, `Ã_yᵀ∇³[w_x]Ã`, `Ã_xyᵀ∇²Ã` and
    /// `Ã_xᵀ∇²Ã_y`, each with its transpose.
    pub(crate) fn pair_terms(
        &self,
        axes: [JointAxis<'f>; 2],
    ) -> Result<Option<JointTerms>, String> {
        let Some(movers) = self.movers(&axes)? else {
            return Ok(None);
        };
        self.sum_rows(|| self.zero_terms(), |row, scratch, sum| {
            let calculus = self.calculus(row, 4)?;
            let zeta = &calculus.zeta;
            let images = &zeta.images;
            let (motions, both) = self.motions(&movers, row, images)?;
            let [x, y] = [&motions[0], &motions[1]];
            let moves: Vec<_> = motions.iter().chain(&both).map(|motion| &motion.w).collect();
            let along = calculus.along(&moves);
            let [along_x, along_y] = [&along[0], &along[1]];
            let fourth = calculus.fourth(&along_x.j, &along_y.j)?;
            let pair = calculus.pair(along_x, along_y, fourth);
            let first = zeta.order_one(&calculus.gradient);
            let second = zeta.order_two(&calculus.gradient, &calculus.hessian);
            let (third_x, third_y) = (calculus.order_three(along_x), calculus.order_three(along_y));
            let mut inner = calculus.order_four(along_x, along_y, &pair);
            let mut score = third_x.dot(&y.w);
            sum.0 += x.w.dot(&second.dot(&y.w));
            if let Some((both, along)) = both.as_ref().zip(along.get(2)) {
                sum.0 += first.dot(&both.w);
                score += &second.dot(&both.w);
                inner += &calculus.order_three(along);
                add_pulled_back(&both.images, &first, &mut sum.1);
                add_symmetrized(&second, &both.images, images, scratch, &mut sum.2);
            }
            add_pulled_back(images, &score, &mut sum.1);
            add_pulled_back(&x.images, &second.dot(&y.w), &mut sum.1);
            add_pulled_back(&y.images, &second.dot(&x.w), &mut sum.1);
            add_zeta_sandwich(&inner, images, images, scratch, &mut sum.2);
            add_symmetrized(&third_y, &x.images, images, scratch, &mut sum.2);
            add_symmetrized(&third_x, &y.images, images, scratch, &mut sum.2);
            add_symmetrized(&second, &x.images, &y.images, scratch, &mut sum.2);
            Ok(())
        })
        .map(Some)
    }

    /// `D_β_a` of the joint Hessian, or of its derivative along one or two `axes`, for every
    /// coefficient axis `a`, or `None` where a design hyperparameter moves no block. A coefficient
    /// axis moves ζ by `z = Ãe_a`, and a design hyperparameter moves that motion by `z_• = Ã_•e_a`.
    /// With two axes a row contributes
    /// `Ãᵀ(∇⁵[w_x, w_y, z] + ∇⁴[w_xy, z] + ∇⁴[w_y, z_x] + ∇⁴[w_x, z_y] + ∇³[z_xy])Ã`,
    /// `Ã_xᵀ(∇⁴[w_y, z] + ∇³[z_y])Ã` and `Ã_yᵀ(∇⁴[w_x, z] + ∇³[z_x])Ã` with their transposes,
    /// and `Ã_xyᵀ∇³[z]Ã + Ã_xᵀ∇³[z]Ã_y` with theirs.
    pub(crate) fn sweep(&self, axes: &[JointAxis<'f>]) -> Result<Option<Vec<Array2<f64>>>, String> {
        let Some(movers) = self.movers(axes)? else {
            return Ok(None);
        };
        let p = self.slices.total;
        let width = self.layout.width;
        let zeros = || vec![Array2::<f64>::zeros((p, p)); p];
        self.sum_rows(zeros, |row, scratch, sum| {
            let sweep = RowSweep::new(self.calculus(row, 3 + axes.len())?);
            let images = sweep.calculus.zeta.images.as_slice();
            let (motions, both) = self.motions(&movers, row, images)?;
            let along = motions
                .iter()
                .map(|motion| sweep.along(&motion.w))
                .collect::<Result<Vec<_>, _>>()?;
            let third_axes = sweep.order_three_axes();
            let third = third_axes.as_slice();
            let fourth: Vec<_> = along.iter().map(|x| sweep.order_four_axes(x)).collect();
            let fourth_both = both
                .as_ref()
                .map(|both| sweep.along(&both.w).map(|along| sweep.order_four_axes(&along)))
                .transpose()?;
            let fifth = match along.as_slice() {
                [x, y] => sweep.order_five_axes(x, y)?,
                _ => Vec::new(),
            };
            let every_axis: &[Array2<f64>] = match fourth.as_slice() {
                [] => third,
                [only] => only,
                _ => &fifth,
            };

            // `Ãᵀ(·)Ã`, and the terms `Lᵀ(·)R` taken with their transposes.
            let mut whole: Vec<SweepPart<'_>> = vec![(every_axis, images)];
            let mut crossed: Vec<(&[ZetaImage], &[ZetaImage], Vec<SweepPart<'_>>)> = Vec::new();
            for (position, motion) in motions.iter().enumerate() {
                let mut middle: Vec<SweepPart<'_>> = Vec::new();
                if let [_, _] = motions.as_slice() {
                    let other = 1 - position;
                    middle.push((&fourth[other], images));
                    middle.push((third, &motions[other].images));
                    whole.push((&fourth[other], &motion.images));
                } else {
                    middle.push((third, images));
                    whole.push((third, &motion.images));
                }
                crossed.push((&motion.images, images, middle));
            }
            if let [x, y] = motions.as_slice() {
                crossed.push((&x.images, &y.images, vec![(third, images)]));
            }
            if let (Some(both), Some(fourth_both)) = (&both, &fourth_both) {
                whole.push((fourth_both, images));
                whole.push((third, &both.images));
                crossed.push((&both.images, images, vec![(third, images)]));
            }
            crossed.retain(|(left, right, _)| !left.is_empty() && !right.is_empty());

            let mut phi = Array2::<f64>::zeros((width, width));
            for (c, out) in sum.iter_mut().enumerate() {
                if combine_sweep(&whole, c, &mut phi) {
                    add_zeta_sandwich(&phi, images, images, scratch, out);
                }
                for (left, right, middle) in &crossed {
                    if combine_sweep(middle, c, &mut phi) {
                        add_symmetrized(&phi, left, right, scratch, out);
                    }
                }
            }
            Ok(())
        })
        .map(Some)
    }
}
