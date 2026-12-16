//! Exact derivatives of the joint objective, its score and its Hessian for a time wiggle on every
//! frame the ζ composition serves (gam#2893), along coefficient directions, baseline-chart
//! coordinates and design ψ, up to the third derivatives of the Hessian that the explicit
//! Jeffreys curvature reads.
//!
//! A row's negative log-likelihood is `ℓ(G(ζ))`. The row coordinate ζ is affine in β. Its
//! z block holds the entry index `h₀`, the exit index `h₁`, the raw derivative index `d`
//! and the wiggle coefficients γ; after it come the linear primaries, which are the slope
//! and the identity-mapped flex coordinates. `G` maps ζ to the primaries. Only three of them
//! are nonlinear: `q₀ = h₀ + B(h₀)·γ`, `q₁ = h₁ + B(h₁)·γ` and `q̇₁ = (1 + B'(h₁)·γ)·d`,
//! and each is at most linear in γ and in `d`. The row Hessian is `Ãᵀ ∇²_ζ(ℓ∘G) Ã`, so
//! `D²H[u, w] = Ãᵀ ∇⁴_ζ(ℓ∘G)[Ãu, Ãw] Ã` and `D³H[u, v, w] = Ãᵀ ∇⁵_ζ(ℓ∘G)[Ãu, Ãv, Ãw] Ã`.
//! A baseline-chart coordinate moves ζ through the index offsets, and a design ψ moves `Ã` itself
//! through the ζ image `Ã_ψ` of its design-derivative row.
//!
//! Each derivative of the composition is Faà di Bruno over the set partitions of the two free
//! axes and the directions: 5 for the third, 15 for the fourth, 52 for the fifth. When a
//! partition puts both free axes in one block, the ℓ contraction of the other blocks weights a
//! curvature of `G` over both axes. When it separates them, an ℓ derivative sits between two
//! one-axis derivatives of `G`. Every derivative of `G` has a closed form in the wiggle basis
//! derivatives. Every ℓ contraction is linear in the ζ-axis direction. So each row contracts
//! once per primary axis, assembles once per ζ axis, and pulls back once per coefficient axis.

use super::information_third::static_row_fifth;
use super::information_third_dynamic::{contract_fifth_all_primary_axes, dynamic_row_fifth};
use super::*;

/// z-block positions of the entry index, the exit index and the raw derivative index; the
/// wiggle coefficients follow.
const ZETA_H0: usize = 0;
const ZETA_H1: usize = 1;
const ZETA_DR: usize = 2;
const ZETA_GAMMA: usize = 3;
/// The wiggle basis derivatives `B⁽⁰⁾..B⁽⁶⁾`: the fifth derivative of `q̇₁` reaches `m₆`.
const WIGGLE_ORDERS: usize = 7;
/// Bits of the directions `u`, `v` and the ζ-axis direction `z` in a subset mask.
const U: u8 = 0b001;
const V: u8 = 0b010;
const Z: u8 = 0b100;

/// One timepoint's basis derivative rows `B⁽ᵏ⁾(h)` and `m_k = B⁽ᵏ⁾(h)·γ`.
type SideBasis = (Vec<Array1<f64>>, [f64; WIGGLE_ORDERS]);

/// One timepoint's image of a ζ direction: its index component `h` and `B⁽ᵏ⁾(h)·γ` of its
/// wiggle component at every order `k`.
#[derive(Clone, Copy)]
struct SideImage {
    h: f64,
    b: [f64; WIGGLE_ORDERS],
}

/// The z-block image of a ζ direction on both timepoints.
#[derive(Clone, Copy)]
struct ZetaDirection {
    entry: SideImage,
    exit: SideImage,
    dr: f64,
}

impl ZetaDirection {
    const ZERO: Self = Self {
        entry: SideImage {
            h: 0.0,
            b: [0.0; WIGGLE_ORDERS],
        },
        exit: SideImage {
            h: 0.0,
            b: [0.0; WIGGLE_ORDERS],
        },
        dr: 0.0,
    };
}

/// The members of a subset mask over the three directions.
fn members(set: u8) -> impl Iterator<Item = usize> {
    (0..3usize).filter(move |&j| set & (1 << j) != 0)
}

/// `Π_{j∈S} h_j` on one timepoint.
fn side_product(dirs: [&SideImage; 3], set: u8) -> f64 {
    members(set).map(|j| dirs[j].h).product()
}

/// `D^{|S|} m_k [S]` on one timepoint,
/// `m_{k+|S|}·Π_{j∈S} h_j + Σ_{j∈S} (B^{(k+|S|−1)}·γ_j)·Π_{i∈S∖j} h_i`.
/// `m_k` is linear in γ and `h` is affine in β, so no other term survives.
fn side_moved_m(m: &[f64; WIGGLE_ORDERS], dirs: [&SideImage; 3], k: usize, set: u8) -> f64 {
    let size = set.count_ones() as usize;
    let mut value = m[k + size] * side_product(dirs, set);
    for j in members(set) {
        value += dirs[j].b[k + size - 1] * side_product(dirs, set & !(1 << j));
    }
    value
}

/// A row's time-wiggle geometry on both timepoints: the basis derivative rows `B⁽ᵏ⁾(h)` and
/// `m_k = B⁽ᵏ⁾(h)·γ`, with `m₁` carrying the identity of `q = h + B(h)·γ`.
struct WiggleRowGeometry {
    dr: f64,
    entry_basis: Vec<Array1<f64>>,
    exit_basis: Vec<Array1<f64>>,
    entry_m: [f64; WIGGLE_ORDERS],
    exit_m: [f64; WIGGLE_ORDERS],
}

impl WiggleRowGeometry {
    fn gamma_width(&self) -> usize {
        self.entry_basis[0].len()
    }

    /// The image of a z-block direction.
    fn direction(&self, z: ArrayView1<'_, f64>) -> ZetaDirection {
        let gamma = z.slice(s![ZETA_GAMMA..]);
        ZetaDirection {
            entry: SideImage {
                h: z[ZETA_H0],
                b: std::array::from_fn(|k| self.entry_basis[k].dot(&gamma)),
            },
            exit: SideImage {
                h: z[ZETA_H1],
                b: std::array::from_fn(|k| self.exit_basis[k].dot(&gamma)),
            },
            dr: z[ZETA_DR],
        }
    }

    /// `Dⁿ(q₀, q₁, q̇₁)[S]` for a nonempty subset `S`.
    fn q_derivative(&self, dirs: [&ZetaDirection; 3], set: u8) -> [f64; 3] {
        let entry = dirs.map(|direction| &direction.entry);
        let exit = dirs.map(|direction| &direction.exit);
        let mut qd1 = side_moved_m(&self.exit_m, exit, 1, set) * self.dr;
        for j in members(set) {
            qd1 += dirs[j].dr * side_moved_m(&self.exit_m, exit, 1, set & !(1 << j));
        }
        [
            side_moved_m(&self.entry_m, entry, 0, set),
            side_moved_m(&self.exit_m, exit, 0, set),
            qd1,
        ]
    }

    /// `D^{1+|S|}(q₀, q₁, q̇₁)[·, S]` over the z-block axes, one row per nonlinear primary.
    fn q_rows(&self, dirs: [&ZetaDirection; 3], set: u8) -> Array2<f64> {
        let size = set.count_ones() as usize;
        let entry = dirs.map(|direction| &direction.entry);
        let exit = dirs.map(|direction| &direction.exit);
        let entry_product = side_product(entry, set);
        let exit_product = side_product(exit, set);
        let mut rows = Array2::<f64>::zeros((3, ZETA_GAMMA + self.gamma_width()));
        rows[[0, ZETA_H0]] = side_moved_m(&self.entry_m, entry, 1, set);
        rows[[1, ZETA_H1]] = side_moved_m(&self.exit_m, exit, 1, set);
        let mut qd1_h1 = side_moved_m(&self.exit_m, exit, 2, set) * self.dr;
        for j in members(set) {
            qd1_h1 += dirs[j].dr * side_moved_m(&self.exit_m, exit, 2, set & !(1 << j));
        }
        rows[[2, ZETA_H1]] = qd1_h1;
        rows[[2, ZETA_DR]] = side_moved_m(&self.exit_m, exit, 1, set);
        for l in 0..self.gamma_width() {
            rows[[0, ZETA_GAMMA + l]] = self.entry_basis[size][l] * entry_product;
            rows[[1, ZETA_GAMMA + l]] = self.exit_basis[size][l] * exit_product;
            let mut qd1_gamma = self.exit_basis[size + 1][l] * exit_product * self.dr;
            for j in members(set) {
                qd1_gamma +=
                    dirs[j].dr * self.exit_basis[size][l] * side_product(exit, set & !(1 << j));
            }
            rows[[2, ZETA_GAMMA + l]] = qd1_gamma;
        }
        rows
    }

    /// `D^{2+|S|}(q₀, q₁, q̇₁)[·, ·, S]` over the z-block axes, one matrix per nonlinear
    /// primary.
    fn q_matrices(&self, dirs: [&ZetaDirection; 3], set: u8) -> [Array2<f64>; 3] {
        let size = set.count_ones() as usize;
        let entry = dirs.map(|direction| &direction.entry);
        let exit = dirs.map(|direction| &direction.exit);
        let entry_product = side_product(entry, set);
        let exit_product = side_product(exit, set);
        let width = ZETA_GAMMA + self.gamma_width();
        let mut q0 = Array2::<f64>::zeros((width, width));
        let mut q1 = Array2::<f64>::zeros((width, width));
        let mut qd1 = Array2::<f64>::zeros((width, width));
        q0[[ZETA_H0, ZETA_H0]] = side_moved_m(&self.entry_m, entry, 2, set);
        q1[[ZETA_H1, ZETA_H1]] = side_moved_m(&self.exit_m, exit, 2, set);
        let mut qd1_hh = side_moved_m(&self.exit_m, exit, 3, set) * self.dr;
        for j in members(set) {
            qd1_hh += dirs[j].dr * side_moved_m(&self.exit_m, exit, 3, set & !(1 << j));
        }
        qd1[[ZETA_H1, ZETA_H1]] = qd1_hh;
        let qd1_hd = side_moved_m(&self.exit_m, exit, 2, set);
        qd1[[ZETA_H1, ZETA_DR]] = qd1_hd;
        qd1[[ZETA_DR, ZETA_H1]] = qd1_hd;
        for l in 0..self.gamma_width() {
            let g = ZETA_GAMMA + l;
            let entry_cross = self.entry_basis[size + 1][l] * entry_product;
            q0[[ZETA_H0, g]] = entry_cross;
            q0[[g, ZETA_H0]] = entry_cross;
            let exit_cross = self.exit_basis[size + 1][l] * exit_product;
            q1[[ZETA_H1, g]] = exit_cross;
            q1[[g, ZETA_H1]] = exit_cross;
            qd1[[ZETA_DR, g]] = exit_cross;
            qd1[[g, ZETA_DR]] = exit_cross;
            let mut qd1_hg = self.exit_basis[size + 2][l] * exit_product * self.dr;
            for j in members(set) {
                qd1_hg += dirs[j].dr
                    * self.exit_basis[size + 1][l]
                    * side_product(exit, set & !(1 << j));
            }
            qd1[[ZETA_H1, g]] = qd1_hg;
            qd1[[g, ZETA_H1]] = qd1_hg;
        }
        [q0, q1, qd1]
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

/// Where the primaries sit in ζ: the nonlinear primaries are the rows of `Ĵ` over the z
/// block, and each linear primary is one ζ coordinate after it.
struct ZetaLayout {
    /// Primary indices of `q₀`, `q₁` and `q̇₁`.
    q: [usize; 3],
    /// `(primary index, ζ index)` of every linear primary.
    linear: Vec<(usize, usize)>,
    z_width: usize,
    width: usize,
}

impl ZetaLayout {
    fn nonlinear_block(&self, m: &Array2<f64>) -> Array2<f64> {
        Array2::from_shape_fn((3, 3), |(i, j)| m[[self.q[i], self.q[j]]])
    }

    /// `Ĵ·ζ`, where `Ĵ = ∂G/∂ζ` has the nonlinear rows `jq` and the identity on the linear
    /// primaries.
    fn primary_image(
        &self,
        jq: &Array2<f64>,
        zeta: &Array1<f64>,
        primary_total: usize,
    ) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(primary_total);
        let z = zeta.slice(s![..self.z_width]);
        for (row, &k) in self.q.iter().enumerate() {
            out[k] = jq.row(row).dot(&z);
        }
        for &(k, index) in &self.linear {
            out[k] = zeta[index];
        }
        out
    }

    /// A nonlinear-primary vector on its primary indices.
    fn on_primaries(&self, values: [f64; 3], primary_total: usize) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(primary_total);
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
        let zw = self.z_width;
        let zz = jq.t().dot(&self.nonlinear_block(m).dot(jq));
        {
            let mut block = phi.slice_mut(s![..zw, ..zw]);
            block += &zz;
        }
        for &(k, zeta) in &self.linear {
            let mut column = Array1::<f64>::zeros(zw);
            for (row, &qk) in self.q.iter().enumerate() {
                column.scaled_add(m[[qk, k]], &jq.row(row));
            }
            {
                let mut lower = phi.slice_mut(s![..zw, zeta]);
                lower += &column;
            }
            {
                let mut upper = phi.slice_mut(s![zeta, ..zw]);
                upper += &column;
            }
            for &(l, zeta_l) in &self.linear {
                phi[[zeta, zeta_l]] += m[[k, l]];
            }
        }
    }

    /// `Φ += Xᵀ M Ĵ + (Xᵀ M Ĵ)ᵀ` for nonlinear rows `X` over the z block.
    fn add_symmetric_half_sandwich(
        &self,
        phi: &mut Array2<f64>,
        x: &Array2<f64>,
        m: &Array2<f64>,
        jq: &Array2<f64>,
    ) {
        let zw = self.z_width;
        let zz = x.t().dot(&self.nonlinear_block(m).dot(jq));
        {
            let mut block = phi.slice_mut(s![..zw, ..zw]);
            block += &zz;
            block += &zz.t();
        }
        for &(k, zeta) in &self.linear {
            let mut column = Array1::<f64>::zeros(zw);
            for (row, &qk) in self.q.iter().enumerate() {
                column.scaled_add(m[[qk, k]], &x.row(row));
            }
            {
                let mut lower = phi.slice_mut(s![..zw, zeta]);
                lower += &column;
            }
            let mut upper = phi.slice_mut(s![zeta, ..zw]);
            upper += &column;
        }
    }

    /// `Φ += Xᵀ M Y + (Xᵀ M Y)ᵀ` for nonlinear rows `X` and `Y` over the z block.
    fn add_symmetric_row_sandwich(
        &self,
        phi: &mut Array2<f64>,
        x: &Array2<f64>,
        m: &Array2<f64>,
        y: &Array2<f64>,
    ) {
        let zz = x.t().dot(&self.nonlinear_block(m).dot(y));
        let mut block = phi.slice_mut(s![..self.z_width, ..self.z_width]);
        block += &zz;
        block += &zz.t();
    }
}

/// The direction-independent ζ frame of a family: its block ranges, where the primaries sit
/// in ζ, and the ζ coordinate of every linear coefficient.
struct ZetaFrame<'a> {
    knots: &'a Array1<f64>,
    degree: usize,
    slices: BlockSlices,
    beta: Array1<f64>,
    primary: FlexPrimarySlices,
    layout: ZetaLayout,
    time_tail: std::ops::Range<usize>,
    /// The ζ index of every slope channel, in the order of `SlopeLayout::primary_channels`: one
    /// for a time-constant slope, three for a follow-up-varying one.
    slope_channels: Vec<usize>,
    /// `(coefficient index, ζ index)` of every identity-mapped flex coefficient.
    identity_images: Vec<(usize, usize)>,
    /// The ζ index of the absorbed influence offset, whose coefficients load through `Z̃_infl`.
    influence_zeta: Option<usize>,
}

/// One row's time-wiggle geometry and the ζ image `Ã` of every coefficient axis.
struct ZetaRow {
    geometry: WiggleRowGeometry,
    images: Vec<ZetaImage>,
}

/// One row's ζ calculus: its geometry and images, the q-map Jacobian `Ĵ` and curvature `D²q`
/// over the z block, and the ℓ derivatives of the family's own row program.
struct ZetaRowCalculus<'a> {
    family: &'a SurvivalMarginalSlopeFamily,
    layout: &'a ZetaLayout,
    geometry: WiggleRowGeometry,
    images: Vec<ZetaImage>,
    jq: Array2<f64>,
    k0: [Array2<f64>; 3],
    gradient: Array1<f64>,
    hessian: Array2<f64>,
    /// `ℓ³[e_k]` along every primary axis `k`, where a sweep over the ζ axes contracts them.
    third_axes: Option<Vec<Array2<f64>>>,
    /// The row program every higher ℓ contraction reads.
    program: ZetaRowProgram<'a>,
}

/// How much of a row's ℓ derivatives its calculus holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ZetaReach {
    /// Contractions along given directions, through order four.
    Directions,
    /// Contractions along every ζ axis, through order four.
    Axes,
    /// Contractions along every ζ axis, through order five.
    FifthAxes,
}

/// `Ã·direction` for the column images `images`.
fn zeta_image_of(images: &[ZetaImage], direction: &Array1<f64>, width: usize) -> Array1<f64> {
    let mut zeta = Array1::<f64>::zeros(width);
    for (c, image) in images.iter().enumerate() {
        if direction[c] != 0.0 {
            for &(index, weight) in image.entries() {
                zeta[index] += weight * direction[c];
            }
        }
    }
    zeta
}

/// `Σ_k w_k·axes[k]` over the primary axes.
fn combine_axes(axes: &[Array2<f64>], weights: &Array1<f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((axes.len(), axes.len()));
    for (axis, &weight) in axes.iter().zip(weights.iter()) {
        if weight != 0.0 {
            out.scaled_add(weight, axis);
        }
    }
    out
}

/// `out += scale·Σ_{(ζ, w)∈image} w·Φ_ζ` over the per-ζ-axis derivatives `phi_axes`.
fn add_combined_axes(phi_axes: &[Array2<f64>], image: &ZetaImage, scale: f64, out: &mut Array2<f64>) {
    for &(zeta, weight) in image.entries() {
        out.scaled_add(scale * weight, &phi_axes[zeta]);
    }
}

/// `acc += Lᵀ Φ R` for one row, where column `c` of `L` is `left[c]` and column `c` of `R`
/// is `right[c]`; `scratch` holds `Φ R`.
fn add_zeta_sandwich(
    phi: &Array2<f64>,
    left: &[ZetaImage],
    right: &[ZetaImage],
    scratch: &mut Array2<f64>,
    acc: &mut Array2<f64>,
) {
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

/// The ζ image `Ã_ψ` of every coefficient axis under a design ψ that moves block `block_idx`
/// through the design-derivative row `x_psi` of row `row`: a marginal row moves both indices, and
/// a slope row moves every slope channel. A follow-up-varying slope lifts a covariate row onto its
/// three channels through the layout's time margin.
fn psi_zeta_images(
    family: &SurvivalMarginalSlopeFamily,
    frame: &ZetaFrame<'_>,
    row: usize,
    block_idx: usize,
    x_psi: &Array1<f64>,
) -> Result<Vec<ZetaImage>, String> {
    let slices = &frame.slices;
    let mut images = vec![ZetaImage::default(); slices.total];
    let (range, channel_rows): (std::ops::Range<usize>, Vec<(usize, Array1<f64>)>) =
        match block_idx {
            1 => (
                slices.marginal.clone(),
                vec![(ZETA_H0, x_psi.clone()), (ZETA_H1, x_psi.clone())],
            ),
            2 => {
                let channel_rows = match (
                    family.slope_layout.time_margin(),
                    frame.slope_channels.as_slice(),
                ) {
                    (Some(margin), channels) => channels
                        .iter()
                        .copied()
                        .zip(margin.lift_row(row, x_psi))
                        .collect(),
                    (None, &[zeta]) => vec![(zeta, x_psi.clone())],
                    (None, channels) => {
                        return Err(format!(
                            "time-wiggle ζ composition: a slope with {} channels records no time \
                             margin to lift a covariate design ψ onto them",
                            channels.len()
                        ));
                    }
                };
                (slices.slope.clone(), channel_rows)
            }
            _ => {
                return Err(format!(
                    "time-wiggle ζ composition: a design ψ on block {block_idx} has no ζ image"
                ));
            }
        };
    for (zeta, design_row) in &channel_rows {
        if design_row.len() != range.len() {
            return Err(format!(
                "time-wiggle ζ composition: a design ψ row has {} entries for a block of width {}",
                design_row.len(),
                range.len()
            ));
        }
        for (local, &value) in design_row.iter().enumerate() {
            images[range.start + local].push(*zeta, value);
        }
    }
    Ok(images)
}

fn unit_vector(len: usize, axis: usize) -> Array1<f64> {
    let mut unit = Array1::zeros(len);
    unit[axis] = 1.0;
    unit
}

/// The terms of `∇⁴_ζ(ℓ∘G)[u, ·]` that do not read the second direction.
struct OrderFourBase {
    dir_u: ZetaDirection,
    ju: Array1<f64>,
    ju1: Array2<f64>,
    ku: [Array2<f64>; 3],
    t_u: Array2<f64>,
}

impl ZetaRowCalculus<'_> {
    /// `ℓ³[direction]` along a primary direction.
    fn third(&self, direction: &Array1<f64>) -> Result<Array2<f64>, String> {
        match &self.third_axes {
            Some(axes) => Ok(combine_axes(axes, direction)),
            None => self.family.zeta_row_third(&self.program, direction),
        }
    }

    /// `ℓ⁴[ju, e_k]` along every primary axis `k`.
    fn fourth_axes(&self, ju: &Array1<f64>) -> Result<Vec<Array2<f64>>, String> {
        let p_primary = self.gradient.len();
        (0..p_primary)
            .map(|k| self.family.zeta_row_fourth(&self.program, ju, &unit_vector(p_primary, k)))
            .collect()
    }

    /// `∇_ζ(ℓ∘G) = Ĵᵀ∇ℓ`.
    fn order_one(&self) -> Array1<f64> {
        let layout = self.layout;
        let mut out = Array1::<f64>::zeros(layout.width);
        for (row, &k) in layout.q.iter().enumerate() {
            let mut z_block = out.slice_mut(s![..layout.z_width]);
            z_block.scaled_add(self.gradient[k], &self.jq.row(row));
        }
        for &(k, zeta) in &layout.linear {
            out[zeta] = self.gradient[k];
        }
        out
    }

    /// `∇²_ζ(ℓ∘G) = Ĵᵀ∇²ℓĴ + Σ_q ∂_qℓ·D²q`.
    fn order_two(&self) -> Array2<f64> {
        let mut phi = Array2::<f64>::zeros((self.layout.width, self.layout.width));
        self.layout.add_full_sandwich(&mut phi, &self.jq, &self.hessian);
        self.layout.add_curvature(&mut phi, &self.gradient, &self.k0);
        phi
    }

    /// `∇³_ζ(ℓ∘G)[x]` for a ζ direction `x`: Faà di Bruno over the 5 set partitions of the two
    /// free axes and `x`.
    fn order_three(&self, x: &Array1<f64>) -> Result<Array2<f64>, String> {
        let (layout, geometry) = (self.layout, &self.geometry);
        let p_primary = self.gradient.len();
        let dir_x = geometry.direction(x.slice(s![..layout.z_width]));
        let dirs = [&ZetaDirection::ZERO, &ZetaDirection::ZERO, &dir_x];
        let jx = layout.primary_image(&self.jq, x, p_primary);
        let jx1 = geometry.q_rows(dirs, Z);
        let mut phi = Array2::<f64>::zeros((layout.width, layout.width));

        // Both free axes in one block.
        layout.add_curvature(&mut phi, &self.hessian.dot(&jx), &self.k0);
        layout.add_curvature(&mut phi, &self.gradient, &geometry.q_matrices(dirs, Z));

        // Free axes in separate blocks.
        layout.add_full_sandwich(&mut phi, &self.jq, &self.third(&jx)?);
        layout.add_symmetric_half_sandwich(&mut phi, &jx1, &self.hessian, &self.jq);
        Ok(phi)
    }

    /// `∇³_ζ(ℓ∘G)[e_ζ]` for every ζ axis.
    fn order_three_axes(&self) -> Result<Vec<Array2<f64>>, String> {
        let width = self.layout.width;
        (0..width)
            .map(|axis| self.order_three(&unit_vector(width, axis)))
            .collect()
    }

    fn order_four_base(&self, u: &Array1<f64>) -> Result<OrderFourBase, String> {
        let layout = self.layout;
        let dir_u = self.geometry.direction(u.slice(s![..layout.z_width]));
        let fixed = [&dir_u, &ZetaDirection::ZERO, &ZetaDirection::ZERO];
        let ju = layout.primary_image(&self.jq, u, self.gradient.len());
        Ok(OrderFourBase {
            ju1: self.geometry.q_rows(fixed, U),
            ku: self.geometry.q_matrices(fixed, U),
            t_u: self.third(&ju)?,
            dir_u,
            ju,
        })
    }

    /// `∇⁴_ζ(ℓ∘G)[u, v]` from the terms `base` of `u`, reading `ℓ⁴[Ĵu, ·]` through `fourth_u`:
    /// Faà di Bruno over the 15 set partitions of the two free axes, `u` and `v`.
    fn order_four_from(
        &self,
        base: &OrderFourBase,
        v: &Array1<f64>,
        fourth_u: impl Fn(&Array1<f64>) -> Result<Array2<f64>, String>,
    ) -> Result<Array2<f64>, String> {
        let (layout, geometry) = (self.layout, &self.geometry);
        let (jq, hessian) = (&self.jq, &self.hessian);
        let p_primary = self.gradient.len();
        let dir_v = geometry.direction(v.slice(s![..layout.z_width]));
        let dirs = [&base.dir_u, &ZetaDirection::ZERO, &dir_v];
        let jv = layout.primary_image(jq, v, p_primary);
        let g2uv = layout.on_primaries(geometry.q_derivative(dirs, U | Z), p_primary);
        let jv1 = geometry.q_rows(dirs, Z);
        let juv2 = geometry.q_rows(dirs, U | Z);
        let mut phi = Array2::<f64>::zeros((layout.width, layout.width));

        // Both free axes in one block: the ℓ contraction of the remaining blocks weights the
        // curvature of G over both axes.
        layout.add_curvature(&mut phi, &(base.t_u.dot(&jv) + hessian.dot(&g2uv)), &self.k0);
        layout.add_curvature(&mut phi, &hessian.dot(&jv), &base.ku);
        layout.add_curvature(&mut phi, &hessian.dot(&base.ju), &geometry.q_matrices(dirs, Z));
        layout.add_curvature(&mut phi, &self.gradient, &geometry.q_matrices(dirs, U | Z));

        // Free axes in separate blocks: an ℓ derivative between one-axis derivatives of G.
        layout.add_full_sandwich(&mut phi, jq, &(fourth_u(&jv)? + self.third(&g2uv)?));
        layout.add_symmetric_half_sandwich(&mut phi, &base.ju1, &self.third(&jv)?, jq);
        layout.add_symmetric_half_sandwich(&mut phi, &jv1, &base.t_u, jq);
        layout.add_symmetric_row_sandwich(&mut phi, &base.ju1, hessian, &jv1);
        layout.add_symmetric_half_sandwich(&mut phi, &juv2, hessian, jq);
        Ok(phi)
    }

    /// `∇⁴_ζ(ℓ∘G)[u, v]` for ζ directions `u` and `v`.
    fn order_four(&self, u: &Array1<f64>, v: &Array1<f64>) -> Result<Array2<f64>, String> {
        let base = self.order_four_base(u)?;
        self.order_four_from(&base, v, |jv| self.family.zeta_row_fourth(&self.program, &base.ju, jv))
    }

    /// `∇⁴_ζ(ℓ∘G)[u, e_ζ]` for every ζ axis, for a ζ direction `u`: the ℓ contractions run once
    /// per primary axis and every ζ axis combines them.
    fn order_four_axes(&self, u: &Array1<f64>) -> Result<Vec<Array2<f64>>, String> {
        let base = self.order_four_base(u)?;
        let fourth_u = self.fourth_axes(&base.ju)?;
        let width = self.layout.width;
        (0..width)
            .map(|axis| {
                self.order_four_from(&base, &unit_vector(width, axis), |jz| {
                    Ok(combine_axes(&fourth_u, jz))
                })
            })
            .collect()
    }

    /// `∇⁵_ζ(ℓ∘G)[u, v, e_ζ]` for every ζ axis, for ζ directions `u` and `v`: Faà di Bruno over
    /// the 52 set partitions of the two free axes, `u`, `v` and the ζ axis. The calculus must reach
    /// [`ZetaReach::FifthAxes`].
    fn order_five_axes(
        &self,
        u_zeta: &Array1<f64>,
        v_zeta: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let (layout, geometry) = (self.layout, &self.geometry);
        let (jq, hessian, gradient) = (&self.jq, &self.hessian, &self.gradient);
        let p_primary = gradient.len();

        // ── Derivatives of G that do not read the ζ axis ──
        let dir_u = geometry.direction(u_zeta.slice(s![..layout.z_width]));
        let dir_v = geometry.direction(v_zeta.slice(s![..layout.z_width]));
        let fixed = [&dir_u, &dir_v, &ZetaDirection::ZERO];
        let ju = layout.primary_image(jq, u_zeta, p_primary);
        let jv = layout.primary_image(jq, v_zeta, p_primary);
        let g2uv = layout.on_primaries(geometry.q_derivative(fixed, U | V), p_primary);
        let ju1 = geometry.q_rows(fixed, U);
        let jv1 = geometry.q_rows(fixed, V);
        let juv2 = geometry.q_rows(fixed, U | V);
        let ku = geometry.q_matrices(fixed, U);
        let kv = geometry.q_matrices(fixed, V);
        let kuv = geometry.q_matrices(fixed, U | V);

        // ── ℓ contractions along u and v, once per primary axis ──
        let fourth_u = self.fourth_axes(&ju)?;
        let fourth_v = self.fourth_axes(&jv)?;
        let fourth_uv = self.fourth_axes(&g2uv)?;
        let fifth = self.family.zeta_row_fifth_all_primary_axes(&self.program, &ju, &jv)?;
        let t_u = self.third(&ju)?;
        let t_v = self.third(&jv)?;
        let q_uv = combine_axes(&fourth_u, &jv);
        let m_z = &q_uv + &self.third(&g2uv)?;
        let c_z = t_u.dot(&jv) + hessian.dot(&g2uv);
        let c_uz = hessian.dot(&jv);
        let c_vz = hessian.dot(&ju);

        // ── ∇⁵_ζ(ℓ∘G)[u, v, e_ζ], once per ζ axis ──
        let mut phi_axes = Vec::with_capacity(layout.width);
        for zeta_axis in 0..layout.width {
            let unit = unit_vector(layout.width, zeta_axis);
            let dir_z = geometry.direction(unit.slice(s![..layout.z_width]));
            let dirs = [&dir_u, &dir_v, &dir_z];
            let jz = layout.primary_image(jq, &unit, p_primary);
            let g2uz = layout.on_primaries(geometry.q_derivative(dirs, U | Z), p_primary);
            let g2vz = layout.on_primaries(geometry.q_derivative(dirs, V | Z), p_primary);
            let g3uvz = layout.on_primaries(geometry.q_derivative(dirs, U | V | Z), p_primary);
            let jz1 = geometry.q_rows(dirs, Z);
            let juz2 = geometry.q_rows(dirs, U | Z);
            let jvz2 = geometry.q_rows(dirs, V | Z);
            let juvz3 = geometry.q_rows(dirs, U | V | Z);
            let t_z = self.third(&jz)?;
            let mut phi = Array2::<f64>::zeros((layout.width, layout.width));

            // Both free axes in one block: the ℓ contraction of the remaining blocks weights
            // the curvature of G over both axes.
            let c_empty = q_uv.dot(&jz)
                + t_z.dot(&g2uv)
                + t_v.dot(&g2uz)
                + t_u.dot(&g2vz)
                + hessian.dot(&g3uvz);
            let c_u = t_v.dot(&jz) + hessian.dot(&g2vz);
            let c_v = t_u.dot(&jz) + hessian.dot(&g2uz);
            let c_uv = hessian.dot(&jz);
            layout.add_curvature(&mut phi, &c_empty, &self.k0);
            layout.add_curvature(&mut phi, &c_u, &ku);
            layout.add_curvature(&mut phi, &c_v, &kv);
            layout.add_curvature(&mut phi, &c_z, &geometry.q_matrices(dirs, Z));
            layout.add_curvature(&mut phi, &c_uv, &kuv);
            layout.add_curvature(&mut phi, &c_uz, &geometry.q_matrices(dirs, U | Z));
            layout.add_curvature(&mut phi, &c_vz, &geometry.q_matrices(dirs, V | Z));
            layout.add_curvature(&mut phi, gradient, &geometry.q_matrices(dirs, U | V | Z));

            // Free axes in separate blocks: an ℓ derivative between one-axis derivatives of G.
            let m_empty = combine_axes(&fifth, &jz)
                + combine_axes(&fourth_uv, &jz)
                + combine_axes(&fourth_v, &g2uz)
                + combine_axes(&fourth_u, &g2vz)
                + self.third(&g3uvz)?;
            let m_u = combine_axes(&fourth_v, &jz) + self.third(&g2vz)?;
            let m_v = combine_axes(&fourth_u, &jz) + self.third(&g2uz)?;
            layout.add_full_sandwich(&mut phi, jq, &m_empty);
            layout.add_symmetric_half_sandwich(&mut phi, &ju1, &m_u, jq);
            layout.add_symmetric_half_sandwich(&mut phi, &jv1, &m_v, jq);
            layout.add_symmetric_half_sandwich(&mut phi, &jz1, &m_z, jq);
            layout.add_symmetric_row_sandwich(&mut phi, &ju1, &t_z, &jv1);
            layout.add_symmetric_row_sandwich(&mut phi, &ju1, &t_v, &jz1);
            layout.add_symmetric_row_sandwich(&mut phi, &jv1, &t_u, &jz1);
            layout.add_symmetric_half_sandwich(&mut phi, &juv2, &t_z, jq);
            layout.add_symmetric_half_sandwich(&mut phi, &juz2, &t_v, jq);
            layout.add_symmetric_half_sandwich(&mut phi, &jvz2, &t_u, jq);
            layout.add_symmetric_row_sandwich(&mut phi, &juv2, hessian, &jz1);
            layout.add_symmetric_row_sandwich(&mut phi, &juz2, hessian, &jv1);
            layout.add_symmetric_row_sandwich(&mut phi, &jvz2, hessian, &ju1);
            layout.add_symmetric_half_sandwich(&mut phi, &juvz3, hessian, jq);
            phi_axes.push(phi);
        }
        Ok(phi_axes)
    }
}

/// `out += scale·Lᵀ values` for one row, where column `c` of `L` is `images[c]`.
fn add_pulled_back(images: &[ZetaImage], values: &Array1<f64>, scale: f64, out: &mut Array1<f64>) {
    for (c, image) in images.iter().enumerate() {
        for &(zeta, weight) in image.entries() {
            out[c] += scale * weight * values[zeta];
        }
    }
}

/// A row's ℓ contractions along primary directions from the family's own row program: the FLEX
/// program through its direction-independent base, or the rigid program at its resolved primary
/// point, each built once per row.
enum ZetaRowProgram<'a> {
    Flex(FlexThirdRowBase),
    Rigid(RigidRowPoint<'a>),
}

/// A rigid row's program point, resolved once per row: its scalar inputs and its primaries in the
/// family's slope frame, and, where the composition reaches order five, its fifth likelihood
/// derivative tensor. Resolving the primaries rebuilds the row's time-wiggle I-spline geometry,
/// and the ζ composition contracts ℓ once per primary axis and direction, so re-resolving them
/// per contraction rebuilt that basis per row, per axis (gam#3304). Every contraction here runs
/// only the jet at this point, and the direction-free fifth tensor is contracted per `(u, v)`.
struct RigidRowPoint<'a> {
    inputs: RigidRowInputs<'a>,
    primaries: Vec<f64>,
    fifth: Option<RigidRowFifth>,
}

/// The fifth likelihood derivatives `ℓ_{abcde}` of a rigid row, in its slope frame.
enum RigidRowFifth {
    Static(Box<[[[[[f64; STATIC_SLOPE_PRIMARIES]; STATIC_SLOPE_PRIMARIES]; STATIC_SLOPE_PRIMARIES]; STATIC_SLOPE_PRIMARIES]; STATIC_SLOPE_PRIMARIES]>),
    Dynamic(Box<[[[[[f64; DYNAMIC_SLOPE_PRIMARIES]; DYNAMIC_SLOPE_PRIMARIES]; DYNAMIC_SLOPE_PRIMARIES]; DYNAMIC_SLOPE_PRIMARIES]; DYNAMIC_SLOPE_PRIMARIES]>),
}

/// A stack `P × P` primary tensor as an `Array2`.
fn primary_square_array<const P: usize>(tensor: [[f64; P]; P]) -> Array2<f64> {
    Array2::from_shape_fn((P, P), |(a, b)| tensor[a][b])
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

/// The flat coefficient vector of `block_states`, in block order.
fn flat_beta(block_states: &[ParameterBlockState]) -> Result<Array1<f64>, String> {
    let views: Vec<ArrayView1<'_, f64>> = block_states.iter().map(|state| state.beta.view()).collect();
    ndarray::concatenate(Axis(0), &views).map_err(|error| error.to_string())
}

impl SurvivalMarginalSlopeFamily {
    /// The ζ frame of this family. A family without a time-wiggle basis has no z block, and the
    /// FLEX row program carries one slope primary, so a follow-up-varying slope beside it has no ζ
    /// frame; both are refused.
    fn timewiggle_zeta_frame(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<ZetaFrame<'_>, String> {
        let flex = self.effective_flex_active(block_states)?;
        if flex && self.slope_is_follow_up_varying() {
            return Err(
                "time-wiggle ζ composition: the FLEX row program carries one slope primary, so a \
                 follow-up-varying slope has no ζ frame"
                    .to_string(),
            );
        }
        let (Some(knots), Some(degree)) =
            (self.time_wiggle_knots.as_ref(), self.time_wiggle_degree)
        else {
            return Err(
                "time-wiggle ζ composition: the family has no time-wiggle basis".to_string(),
            );
        };
        let slices = block_slices(self, block_states);
        let mut primary = flex_primary_slices(self);
        if !flex {
            // The rigid row program's own frame: four primaries, or six beside a follow-up-varying
            // slope.
            primary.total = self.core_primary_dimension();
        }
        let time_tail = self.time_wiggle_range();
        let z_width = ZETA_GAMMA + time_tail.len();
        let q = [primary.q0, primary.q1, primary.qd1];
        let linear: Vec<(usize, usize)> = (0..primary.total)
            .filter(|k| !q.contains(k))
            .enumerate()
            .map(|(position, k)| (k, z_width + position))
            .collect();
        let mut zeta_of_primary = vec![None; primary.total];
        for &(k, zeta) in &linear {
            zeta_of_primary[k] = Some(zeta);
        }
        let slope_channels = self
            .slope_layout
            .primary_channels()
            .as_slice()
            .iter()
            .map(|&(slope_primary, design)| {
                zeta_of_primary[slope_primary].ok_or_else(|| {
                    format!(
                        "time-wiggle ζ composition: the slope primary {slope_primary} of a \
                         {}-column channel has no ζ coordinate",
                        design.ncols()
                    )
                })
            })
            .collect::<Result<Vec<usize>, String>>()?;
        let mut identity_images = Vec::new();
        for (primary_range, joint_range) in flex_identity_block_pairs(&primary, &slices) {
            if primary_range.len() != joint_range.len() {
                return Err(format!(
                    "time-wiggle ζ composition: flex primaries {primary_range:?} and \
                     coefficients {joint_range:?} differ in width"
                ));
            }
            for local in 0..primary_range.len() {
                let zeta = zeta_of_primary[primary_range.start + local].ok_or_else(|| {
                    "time-wiggle ζ composition: a flex primary has no ζ coordinate".to_string()
                })?;
                identity_images.push((joint_range.start + local, zeta));
            }
        }
        let influence_zeta = primary
            .infl
            .map(|k| {
                zeta_of_primary[k].ok_or_else(|| {
                    "time-wiggle ζ composition: the influence primary has no ζ coordinate".to_string()
                })
            })
            .transpose()?;
        let layout = ZetaLayout {
            q,
            width: z_width + linear.len(),
            z_width,
            linear,
        };
        Ok(ZetaFrame {
            knots,
            degree,
            slices,
            beta: flat_beta(block_states)?,
            primary,
            layout,
            time_tail,
            slope_channels,
            identity_images,
            influence_zeta,
        })
    }

    /// Row `row`'s design rows, indices and wiggle basis derivatives, and the ζ image of every
    /// coefficient axis.
    fn timewiggle_zeta_row(
        &self,
        frame: &ZetaFrame<'_>,
        block_states: &[ParameterBlockState],
        row: usize,
    ) -> Result<ZetaRow, String> {
        let slices = &frame.slices;
        let p_base = frame.time_tail.start;
        let gamma_width = frame.time_tail.len();
        let beta_time = &block_states[0].beta;
        let beta_base = beta_time.slice(s![..p_base]);
        let gamma = beta_time.slice(s![frame.time_tail.clone()]);
        let entry_chunk = self
            .design_entry
            .try_row_chunk(row..row + 1)
            .map_err(|e| format!("design_entry try_row_chunk: {e}"))?;
        let exit_chunk = self
            .design_exit
            .try_row_chunk(row..row + 1)
            .map_err(|e| format!("design_exit try_row_chunk: {e}"))?;
        let derivative_chunk = self
            .design_derivative_exit
            .try_row_chunk(row..row + 1)
            .map_err(|e| format!("design_derivative_exit try_row_chunk: {e}"))?;
        let marginal_chunk = self
            .marginal_design
            .try_row_chunk(row..row + 1)
            .map_err(|e| format!("marginal_design try_row_chunk: {e}"))?;
        let xe = entry_chunk.row(0).slice(s![..p_base]).to_owned();
        let xx = exit_chunk.row(0).slice(s![..p_base]).to_owned();
        let xd = derivative_chunk.row(0).slice(s![..p_base]).to_owned();
        let mr = marginal_chunk.row(0);
        let bm = block_states[1].eta[row];
        let h0 = xe.dot(&beta_base) + self.offset_entry[row] + bm;
        let h1 = xx.dot(&beta_base) + self.offset_exit[row] + bm;
        let dr = xd.dot(&beta_base) + self.derivative_offset_exit[row];
        let side = |h: f64| -> Result<SideBasis, String> {
            let seed = Array1::from_vec(vec![h]);
            let mut basis = Vec::with_capacity(WIGGLE_ORDERS);
            for order in 0..WIGGLE_ORDERS {
                let rows = monotone_wiggle_basis_with_derivative_order(
                    seed.view(),
                    frame.knots,
                    frame.degree,
                    order,
                )?;
                if rows.ncols() != gamma_width {
                    return Err(format!(
                        "time-wiggle ζ composition: basis derivative {order} has {} columns for \
                         {gamma_width} wiggle coefficients",
                        rows.ncols()
                    ));
                }
                basis.push(rows.row(0).to_owned());
            }
            let mut m: [f64; WIGGLE_ORDERS] = std::array::from_fn(|k| basis[k].dot(&gamma));
            m[1] += 1.0;
            Ok((basis, m))
        };
        let (entry_basis, entry_m) = side(h0)?;
        let (exit_basis, exit_m) = side(h1)?;

        let mut images = vec![ZetaImage::default(); slices.total];
        for a in 0..p_base {
            let image = &mut images[slices.time.start + a];
            image.push(ZETA_H0, xe[a]);
            image.push(ZETA_H1, xx[a]);
            image.push(ZETA_DR, xd[a]);
        }
        for l in 0..gamma_width {
            images[slices.time.start + p_base + l].push(ZETA_GAMMA + l, 1.0);
        }
        for j in 0..slices.marginal.len() {
            let image = &mut images[slices.marginal.start + j];
            image.push(ZETA_H0, mr[j]);
            image.push(ZETA_H1, mr[j]);
        }
        let slope_designs = self.slope_layout.primary_channels();
        for (channel, &zeta) in frame.slope_channels.iter().enumerate() {
            let chunk = slope_designs.as_slice()[channel]
                .1
                .try_row_chunk(row..row + 1)
                .map_err(|e| format!("slope channel design try_row_chunk: {e}"))?;
            for (b, &value) in chunk.row(0).iter().enumerate() {
                images[slices.slope.start + b].push(zeta, value);
            }
        }
        for &(joint, zeta) in &frame.identity_images {
            images[joint].push(zeta, 1.0);
        }
        if let (Some(zeta), Some(range), Some(z_tilde)) = (
            frame.influence_zeta,
            slices.influence.as_ref(),
            self.influence_absorber.as_ref(),
        ) {
            for (local, &value) in z_tilde.row(row).iter().enumerate() {
                images[range.start + local].push(zeta, value);
            }
        }
        Ok(ZetaRow {
            geometry: WiggleRowGeometry {
                dr,
                entry_basis,
                exit_basis,
                entry_m,
                exit_m,
            },
            images,
        })
    }

    /// Row `row`'s ζ calculus from the family's own row program: the FLEX base, built through the
    /// order-five moments where `reach` asks for them and the order-four moments otherwise, or the
    /// rigid row program with its closed-form likelihood derivatives.
    fn timewiggle_zeta_row_calculus<'a>(
        &'a self,
        frame: &'a ZetaFrame<'_>,
        block_states: &[ParameterBlockState],
        row: usize,
        reach: ZetaReach,
    ) -> Result<ZetaRowCalculus<'a>, String> {
        let fifth_order = reach == ZetaReach::FifthAxes;
        let ZetaRow { geometry, images } = self.timewiggle_zeta_row(frame, block_states, row)?;
        let zero = [&ZetaDirection::ZERO; 3];
        let jq = geometry.q_rows(zero, 0);
        let k0 = geometry.q_matrices(zero, 0);
        let (gradient, hessian, program) = if self.flex_active() {
            let q_geom = self.row_dynamic_q_geometry(row, block_states)?;
            let (_, gradient, hessian) = self.compute_row_flex_primary_gradient_hessian_exact(
                row,
                block_states,
                &q_geom,
                &frame.primary,
            )?;
            let base = if fifth_order {
                self.build_row_flex_fifth_base_with_states(row, block_states, &frame.primary)?
            } else {
                self.build_row_flex_third_base_with_states(row, block_states, &frame.primary)?
            };
            (gradient, hessian, ZetaRowProgram::Flex(base))
        } else {
            let point = self.rigid_row_point(block_states, row, fifth_order)?;
            let (gradient, hessian) = self.rigid_row_point_gradient_hessian(&point)?;
            (gradient, hessian, ZetaRowProgram::Rigid(point))
        };
        let p_primary = frame.primary.total;
        let third_axes = (reach != ZetaReach::Directions)
            .then(|| {
                (0..p_primary)
                    .map(|k| self.zeta_row_third(&program, &unit_vector(p_primary, k)))
                    .collect::<Result<Vec<_>, String>>()
            })
            .transpose()?;
        Ok(ZetaRowCalculus {
            family: self,
            layout: &frame.layout,
            geometry,
            images,
            jq,
            k0,
            gradient,
            hessian,
            third_axes,
            program,
        })
    }

    /// Row `row`'s rigid program point, with its fifth likelihood derivatives where `fifth_order`
    /// holds.
    fn rigid_row_point(
        &self,
        block_states: &[ParameterBlockState],
        row: usize,
        fifth_order: bool,
    ) -> Result<RigidRowPoint<'_>, String> {
        let inputs = rigid_row_inputs(self, block_states, row, "survival marginal-slope ζ rigid row")?;
        let primaries = in_slope_frame!(self, P, Frame, {
            rigid_row_kernel_primaries::<P, Frame>(self, block_states, row)?.to_vec()
        });
        let fifth = if !fifth_order {
            None
        } else if self.anchored_law_active() {
            // The anchor is an implicit function of the declared law; its derivatives exist only
            // through the jet lift, which stops at order four (gam#2923).
            return Err(format!(
                "survival marginal-slope ζ rigid row {row}: the fifth likelihood derivatives are \
                 the Gaussian lowering's closed form, which a declared latent law does not have"
            ));
        } else if self.slope_is_follow_up_varying() {
            let point = rigid_frame_point::<DYNAMIC_SLOPE_PRIMARIES>(&primaries)?;
            Some(RigidRowFifth::Dynamic(Box::new(dynamic_row_fifth(&point, &inputs)?)))
        } else {
            let point = rigid_frame_point::<STATIC_SLOPE_PRIMARIES>(&primaries)?;
            Some(RigidRowFifth::Static(Box::new(static_row_fifth(&point, &inputs)?)))
        };
        Ok(RigidRowPoint {
            inputs,
            primaries,
            fifth,
        })
    }

    /// The rigid row program's primary gradient and Hessian at `point`.
    fn rigid_row_point_gradient_hessian(
        &self,
        point: &RigidRowPoint<'_>,
    ) -> Result<(Array1<f64>, Array2<f64>), String> {
        in_slope_frame!(self, P, Frame, {
            let primaries = rigid_frame_point::<P>(&point.primaries)?;
            let (_, gradient, hessian) =
                Self::rigid_gradient_hessian_at::<P, Frame>(&primaries, &point.inputs)?;
            Ok((gradient, hessian))
        })
    }

    /// `ℓ³[dir]` of the row `program` describes.
    fn zeta_row_third(
        &self,
        program: &ZetaRowProgram<'_>,
        dir: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        match program {
            ZetaRowProgram::Flex(base) => self.row_flex_third_contract_from_base(base, dir),
            ZetaRowProgram::Rigid(point) => in_slope_frame!(self, P, Frame, {
                let primaries = rigid_frame_point::<P>(&point.primaries)?;
                Ok(primary_square_array(Self::rigid_third_contracted_at::<P, Frame>(
                    &primaries,
                    &point.inputs,
                    dir.view(),
                )?))
            }),
        }
    }

    /// `Σ_{cde} ℓ_{abcde} u_c v_d (e_k)_e` for every primary axis `k` of the row `program`
    /// describes.
    fn zeta_row_fifth_all_primary_axes(
        &self,
        program: &ZetaRowProgram<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        match program {
            ZetaRowProgram::Flex(base) => {
                self.row_flex_fifth_contract_all_primary_axes_from_base(base, u, v)
            }
            ZetaRowProgram::Rigid(point) => match &point.fifth {
                Some(RigidRowFifth::Static(fifth)) => contract_fifth_all_primary_axes(fifth, u, v),
                Some(RigidRowFifth::Dynamic(fifth)) => contract_fifth_all_primary_axes(fifth, u, v),
                None => Err(format!(
                    "survival marginal-slope ζ rigid row {}: a fifth contraction reads a row \
                     point resolved without its fifth likelihood derivatives",
                    point.inputs.row
                )),
            },
        }
    }

    /// `ℓ⁴[u, v]` of the row `program` describes.
    fn zeta_row_fourth(
        &self,
        program: &ZetaRowProgram<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        match program {
            ZetaRowProgram::Flex(base) => self.row_flex_fourth_contract_from_base(base, u, v),
            ZetaRowProgram::Rigid(point) => in_slope_frame!(self, P, Frame, {
                let primaries = rigid_frame_point::<P>(&point.primaries)?;
                Ok(primary_square_array(Self::rigid_fourth_contracted_at::<P, Frame>(
                    &primaries,
                    &point.inputs,
                    u.view(),
                    v.view(),
                )?))
            }),
        }
    }
}

/// What a derivative of the joint objective is taken along. Each kind moves every row's ζ; only a
/// design ψ also moves the ζ images `Ã` of the coefficients.
pub(crate) enum ZetaCoordinate<'a> {
    /// A coefficient direction `v`: ζ moves by `Ãv`.
    Coefficient(&'a Array1<f64>),
    /// A baseline-chart coordinate (gam#3061): ζ moves by the chart's offsets.
    Baseline(usize),
    /// A design ψ (gam#2893): `Ã` moves by `Ã_ψ`, so ζ moves by `Ã_ψβ`.
    Design(DesignCoordinate<'a>),
}

/// A design ψ on the design of block `block`, with the row map of its design derivative.
pub(crate) struct DesignCoordinate<'a> {
    block: usize,
    local: usize,
    width: usize,
    label: &'static str,
    derivative: &'a crate::custom_family::CustomFamilyBlockPsiDerivative,
    rows: crate::custom_family::PsiDesignMap,
}

/// How one row moves along a coordinate, or to second order along a pair: `w` moves ζ, and
/// `images` moves `Ã` where the coordinate does.
struct ZetaMotion {
    w: Array1<f64>,
    images: Option<Vec<ZetaImage>>,
}

impl ZetaMotion {
    /// The motion of a chart that moves the entry index, the exit index and the raw derivative
    /// index.
    fn of_chart([entry, exit, derivative_exit, _]: [f64; 4], width: usize) -> Self {
        let mut w = Array1::<f64>::zeros(width);
        w[ZETA_H0] = entry;
        w[ZETA_H1] = exit;
        w[ZETA_DR] = derivative_exit;
        Self { w, images: None }
    }
}

/// How one row moves along a pair of coordinates: along each, and to second order where the pair
/// has a mixed motion.
struct ZetaPairMotion {
    i: ZetaMotion,
    j: ZetaMotion,
    ij: Option<ZetaMotion>,
}

/// A pair of coordinates, with the row map of the mixed design derivative where both move one
/// design.
struct ZetaPair<'a> {
    i: &'a ZetaCoordinate<'a>,
    j: &'a ZetaCoordinate<'a>,
    design_ij: Option<(usize, crate::custom_family::PsiDesignMap)>,
}

/// The working matrices of one block of rows.
struct ZetaScratch {
    /// `Φ R` of a pull-back `Lᵀ Φ R`.
    half: Array2<f64>,
    /// One coefficient axis's combination of the per-ζ-axis derivatives.
    phi: Array2<f64>,
}

impl ZetaScratch {
    /// `out += Lᵀ Φ R + Rᵀ Φ L`.
    fn add_pair(&mut self, phi: &Array2<f64>, left: &[ZetaImage], right: &[ZetaImage], out: &mut Array2<f64>) {
        add_zeta_sandwich(phi, left, right, &mut self.half, out);
        add_zeta_sandwich(phi, right, left, &mut self.half, out);
    }

    /// `acc[c] += Lᵀ Φ_c R` for every coefficient axis `c`, plus its transpose where `L` is not
    /// `R`. `Φ_c = weight·Σ Σ_ζ K_{ζc}·Φ_ζ` over the `terms`, which pair the derivatives `Φ_ζ`
    /// along the ζ axes with the images `K` that carry coefficient axes onto them.
    fn sweep(
        &mut self,
        terms: &[(&[Array2<f64>], &[ZetaImage])],
        weight: f64,
        left: &[ZetaImage],
        right: &[ZetaImage],
        acc: &mut [Array2<f64>],
    ) {
        for (c, target) in acc.iter_mut().enumerate() {
            if terms.iter().all(|(_, images)| images[c].entries().is_empty()) {
                continue;
            }
            self.phi.fill(0.0);
            for (phi_axes, images) in terms {
                add_combined_axes(phi_axes, &images[c], weight, &mut self.phi);
            }
            add_zeta_sandwich(&self.phi, left, right, &mut self.half, target);
            if !std::ptr::eq(left, right) {
                add_zeta_sandwich(&self.phi, right, left, &mut self.half, target);
            }
        }
    }
}

/// The value, score and Hessian channels of a derivative of the joint objective.
type ZetaTerms = (f64, Array1<f64>, Array2<f64>);

/// The derivatives of the joint objective along coordinates that move ζ. With `ζ = Ãβ + o`, a
/// coordinate `i` moves ζ by `w_i = Ã_iβ + o_i` and the images by `Ã_i`, and a pair moves them by
/// `w_ij` and `Ã_ij`. The evaluators below are the first and second derivatives of
/// `ℓ(G(ζ))`, `∇_β = Ãᵀ∇` and `H = Ãᵀ∇²Ã` along such coordinates, and the derivatives of those
/// Hessians along every coefficient axis. A motion that is zero drops its terms.
impl SurvivalMarginalSlopeFamily {
    /// Whether the ζ composition serves this family (gam#2893): a time wiggle with a single score
    /// slope. The FLEX row program serves a time-constant slope. The rigid program serves a
    /// time-constant or follow-up-varying slope on its own four or six primaries.
    pub(crate) fn timewiggle_zeta_available(&self) -> bool {
        self.flex_timewiggle_active()
            && !self.per_z_slope_active()
            && !(self.flex_active() && self.slope_is_follow_up_varying())
    }

    /// Whether the ζ composition serves the order-five sweeps: the Jeffreys third information
    /// derivative and the ψ-mixed third information derivatives. The FLEX base carries a declared
    /// latent law through its anchored timepoints (gam#2948); the rigid row reads the Gaussian
    /// lowering's closed-form fifth tensor, which a declared law does not have (gam#3304).
    pub(crate) fn timewiggle_zeta_fifth_available(&self) -> bool {
        self.timewiggle_zeta_available() && (self.flex_active() || !self.anchored_law_active())
    }

    /// The design ψ `psi_index` as a coordinate, or `None` where the family has no ψ block for it.
    pub(crate) fn zeta_design_coordinate<'a>(
        &self,
        derivative_blocks: &'a [Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<Option<ZetaCoordinate<'a>>, String> {
        let Some((block, local, width, label)) = self.psi_block_info(derivative_blocks, psi_index)?
        else {
            return Ok(None);
        };
        let derivative = &derivative_blocks[block][local];
        let rows = crate::custom_family::resolve_custom_family_x_psi_map(
            derivative,
            self.n,
            width,
            0..self.n,
            label,
            &gam_runtime::resource::ResourcePolicy::default_library(),
        )
        .map_err(|error| error.to_string())?;
        Ok(Some(ZetaCoordinate::Design(DesignCoordinate {
            block,
            local,
            width,
            label,
            derivative,
            rows,
        })))
    }

    fn zeta_pair<'a>(
        &self,
        i: &'a ZetaCoordinate<'a>,
        j: &'a ZetaCoordinate<'a>,
    ) -> Result<ZetaPair<'a>, String> {
        let design_ij = match (i, j) {
            (ZetaCoordinate::Design(a), ZetaCoordinate::Design(b)) if a.block == b.block => {
                let rows = crate::custom_family::resolve_custom_family_x_psi_psi_map(
                    a.derivative,
                    b.derivative,
                    b.local,
                    self.n,
                    a.width,
                    0..self.n,
                    a.label,
                    &gam_runtime::resource::ResourcePolicy::default_library(),
                )
                .map_err(|error| error.to_string())?;
                Some((a.block, rows))
            }
            _ => None,
        };
        Ok(ZetaPair { i, j, design_ij })
    }

    /// The motion of row `row` under the design-derivative rows `rows` of block `block`.
    fn zeta_design_motion(
        &self,
        frame: &ZetaFrame<'_>,
        row: usize,
        block: usize,
        rows: &crate::custom_family::PsiDesignMap,
    ) -> Result<ZetaMotion, String> {
        let x_psi = rows
            .row_vector(row)
            .map_err(|error| format!("time-wiggle design ψ row {row}: {error}"))?;
        let images = psi_zeta_images(self, frame, row, block, &x_psi)?;
        Ok(ZetaMotion {
            w: zeta_image_of(&images, &frame.beta, frame.layout.width),
            images: Some(images),
        })
    }

    fn zeta_motion(
        &self,
        frame: &ZetaFrame<'_>,
        calc: &ZetaRowCalculus<'_>,
        row: usize,
        coordinate: &ZetaCoordinate<'_>,
    ) -> Result<ZetaMotion, String> {
        let width = frame.layout.width;
        match coordinate {
            ZetaCoordinate::Coefficient(v) if v.len() != calc.images.len() => Err(format!(
                "time-wiggle ζ composition: a coefficient direction of length {} for {} coefficients",
                v.len(),
                calc.images.len()
            )),
            ZetaCoordinate::Coefficient(v) => Ok(ZetaMotion {
                w: zeta_image_of(&calc.images, v, width),
                images: None,
            }),
            ZetaCoordinate::Baseline(axis) => {
                let geometry = self.rigid_baseline_geometry()?;
                Self::rigid_baseline_primary_first::<4>(geometry, row, *axis)
                    .map(|offsets| ZetaMotion::of_chart(offsets, width))
            }
            ZetaCoordinate::Design(design) => {
                self.zeta_design_motion(frame, row, design.block, &design.rows)
            }
        }
    }

    fn zeta_pair_motion(
        &self,
        frame: &ZetaFrame<'_>,
        calc: &ZetaRowCalculus<'_>,
        row: usize,
        pair: &ZetaPair<'_>,
    ) -> Result<ZetaPairMotion, String> {
        let width = frame.layout.width;
        let i = self.zeta_motion(frame, calc, row, pair.i)?;
        let j = self.zeta_motion(frame, calc, row, pair.j)?;
        // `∂_v(Ã_ψβ) = Ã_ψv`.
        let along = |design: &ZetaMotion, v: &Array1<f64>| {
            design.images.as_ref().map(|images| ZetaMotion {
                w: zeta_image_of(images, v, width),
                images: None,
            })
        };
        let ij = match (pair.i, pair.j) {
            (ZetaCoordinate::Baseline(a), ZetaCoordinate::Baseline(b)) => {
                let geometry = self.rigid_baseline_geometry()?;
                let offsets = Self::rigid_baseline_primary_second::<4>(geometry, row, *a, *b)?;
                Some(ZetaMotion::of_chart(offsets, width))
            }
            (ZetaCoordinate::Coefficient(v), ZetaCoordinate::Design(_)) => along(&j, v),
            (ZetaCoordinate::Design(_), ZetaCoordinate::Coefficient(v)) => along(&i, v),
            _ => pair
                .design_ij
                .as_ref()
                .map(|(block, rows)| self.zeta_design_motion(frame, row, *block, rows))
                .transpose()?,
        };
        Ok(ZetaPairMotion { i, j, ij })
    }

    /// Sum `add` over the rows `row_weights` keeps, on the deterministic pairwise tree.
    fn sum_zeta_rows<T: Send>(
        &self,
        frame: &ZetaFrame<'_>,
        block_states: &[ParameterBlockState],
        reach: ZetaReach,
        row_weights: &[f64],
        zeros: impl Fn() -> T + Sync,
        merge: impl Fn(T, T) -> T + Sync,
        add: impl Fn(&ZetaRowCalculus<'_>, usize, &mut ZetaScratch, &mut T) -> Result<(), String> + Sync,
    ) -> Result<T, String> {
        let width = frame.layout.width;
        gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| {
                let mut total = zeros();
                let mut scratch = ZetaScratch {
                    half: Array2::zeros((width, frame.slices.total)),
                    phi: Array2::zeros((width, width)),
                };
                for row in range {
                    if row_weights[row] != 0.0 {
                        let calc = self.timewiggle_zeta_row_calculus(frame, block_states, row, reach)?;
                        add(&calc, row, &mut scratch, &mut total)?;
                    }
                }
                Ok(total)
            },
            |left, right| Ok(merge(left, right)),
        )
        .map(|total| total.unwrap_or_else(zeros))
    }

    fn sum_zeta_terms(
        &self,
        frame: &ZetaFrame<'_>,
        block_states: &[ParameterBlockState],
        row_weights: &[f64],
        add: impl Fn(&ZetaRowCalculus<'_>, usize, &mut ZetaScratch, &mut ZetaTerms) -> Result<(), String>
        + Sync,
    ) -> Result<ZetaTerms, String> {
        let p_total = frame.slices.total;
        self.sum_zeta_rows(
            frame,
            block_states,
            ZetaReach::Directions,
            row_weights,
            || (0.0, Array1::zeros(p_total), Array2::zeros((p_total, p_total))),
            |left, right| (left.0 + right.0, left.1 + right.1, left.2 + right.2),
            add,
        )
    }

    fn sum_zeta_axes(
        &self,
        frame: &ZetaFrame<'_>,
        block_states: &[ParameterBlockState],
        reach: ZetaReach,
        row_weights: &[f64],
        add: impl Fn(&ZetaRowCalculus<'_>, usize, &mut ZetaScratch, &mut Vec<Array2<f64>>) -> Result<(), String>
        + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        let p_total = frame.slices.total;
        self.sum_zeta_rows(
            frame,
            block_states,
            reach,
            row_weights,
            || vec![Array2::zeros((p_total, p_total)); p_total],
            |mut left, right| {
                for (a, b) in left.iter_mut().zip(&right) {
                    *a += b;
                }
                left
            },
            add,
        )
    }

    /// `∂_i ℓ̄`, `∂_i ∇_β ℓ̄` and `∂_i H` along a coordinate `i` under the row measure
    /// `row_weights`. A row contributes `∇·w`, `Ã_iᵀ∇ + Ãᵀ∇²w` and
    /// `Ãᵀ∇³[w]Ã + Ã_iᵀ∇²Ã + Ãᵀ∇²Ã_i`.
    pub(crate) fn timewiggle_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        coordinate: &ZetaCoordinate<'_>,
        row_weights: &[f64],
    ) -> Result<ExactNewtonJointPsiTerms, String> {
        let frame = self.timewiggle_zeta_frame(block_states)?;
        let (objective_psi, score_psi, hessian_psi) = self.sum_zeta_terms(
            &frame,
            block_states,
            row_weights,
            |calc, row, scratch, (objective, score, hessian)| {
                let (weight, images) = (row_weights[row], &calc.images);
                let motion = self.zeta_motion(&frame, calc, row, coordinate)?;
                let gradient = calc.order_one();
                let second = calc.order_two();
                *objective += weight * gradient.dot(&motion.w);
                add_pulled_back(images, &second.dot(&motion.w), weight, score);
                let third_w = calc.order_three(&motion.w)? * weight;
                add_zeta_sandwich(&third_w, images, images, &mut scratch.half, hessian);
                if let Some(moved) = &motion.images {
                    add_pulled_back(moved, &gradient, weight, score);
                    scratch.add_pair(&(second * weight), moved, images, hessian);
                }
                Ok(())
            },
        )?;
        Ok(ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        })
    }

    /// `∂²_ij ℓ̄`, `∂²_ij ∇_β ℓ̄` and `∂²_ij H` along a pair of coordinates under the row measure
    /// `row_weights`. A row contributes `∇·w_ij + w_iᵀ∇²w_j`,
    /// `Ã_ijᵀ∇ + Ã_iᵀ∇²w_j + Ã_jᵀ∇²w_i + Ãᵀ(∇³[w_j]w_i + ∇²w_ij)` and
    /// `Ãᵀ(∇⁴[w_i, w_j] + ∇³[w_ij])Ã`, plus `Ã_iᵀ∇³[w_j]Ã`, `Ã_jᵀ∇³[w_i]Ã`, `Ã_ijᵀ∇²Ã` and
    /// `Ã_iᵀ∇²Ã_j`, each with its transpose. Along a coefficient direction `j` the Hessian channel
    /// is the drift `D_β ∂_i H[v]`.
    pub(crate) fn timewiggle_psi_pair_terms(
        &self,
        block_states: &[ParameterBlockState],
        i: &ZetaCoordinate<'_>,
        j: &ZetaCoordinate<'_>,
        row_weights: &[f64],
    ) -> Result<ExactNewtonJointPsiSecondOrderTerms, String> {
        let frame = self.timewiggle_zeta_frame(block_states)?;
        let pair = self.zeta_pair(i, j)?;
        let (objective_psi_psi, score_psi_psi, hessian_psi_psi) = self.sum_zeta_terms(
            &frame,
            block_states,
            row_weights,
            |calc, row, scratch, (objective, score, hessian)| {
                let (weight, images) = (row_weights[row], &calc.images);
                let ZetaPairMotion { i, j, ij } = self.zeta_pair_motion(&frame, calc, row, &pair)?;
                let second = calc.order_two();
                let second_j = second.dot(&j.w);
                let third_j = calc.order_three(&j.w)?;
                *objective += weight * i.w.dot(&second_j);
                add_pulled_back(images, &third_j.dot(&i.w), weight, score);
                let mut inner = calc.order_four(&i.w, &j.w)?;
                if let Some(ij) = &ij {
                    let gradient = calc.order_one();
                    *objective += weight * gradient.dot(&ij.w);
                    add_pulled_back(images, &second.dot(&ij.w), weight, score);
                    inner += &calc.order_three(&ij.w)?;
                    if let Some(moved_ij) = &ij.images {
                        add_pulled_back(moved_ij, &gradient, weight, score);
                        scratch.add_pair(&(&second * weight), moved_ij, images, hessian);
                    }
                }
                add_zeta_sandwich(&(inner * weight), images, images, &mut scratch.half, hessian);
                if let Some(moved_i) = &i.images {
                    add_pulled_back(moved_i, &second_j, weight, score);
                    scratch.add_pair(&(third_j * weight), moved_i, images, hessian);
                }
                if let Some(moved_j) = &j.images {
                    add_pulled_back(moved_j, &second.dot(&i.w), weight, score);
                    let third_i = calc.order_three(&i.w)? * weight;
                    scratch.add_pair(&third_i, moved_j, images, hessian);
                }
                if let (Some(moved_i), Some(moved_j)) = (&i.images, &j.images) {
                    scratch.add_pair(&(second * weight), moved_i, moved_j, hessian);
                }
                Ok(())
            },
        )?;
        Ok(ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi,
            hessian_psi_psi_operator: None,
        })
    }

    /// `D_β H[e_a]` along every coefficient axis `a`: a row contributes `Ãᵀ∇³[Ãe_a]Ã`.
    pub(crate) fn timewiggle_joint_hessian_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Vec<Array2<f64>>, String> {
        let frame = self.timewiggle_zeta_frame(block_states)?;
        self.sum_zeta_axes(
            &frame,
            block_states,
            ZetaReach::Axes,
            &vec![1.0; self.n],
            |calc, _, scratch, acc| {
                let images = calc.images.as_slice();
                scratch.sweep(&[(&calc.order_three_axes()?, images)], 1.0, images, images, acc);
                Ok(())
            },
        )
    }

    /// `{D_β_a ∂_i H}` along every coefficient axis `a` for a coordinate `i`, under the row measure
    /// `row_weights`. With `z = Ãe_a` and `z_i = Ã_ie_a`, a row contributes
    /// `Ãᵀ(∇⁴[w, z] + ∇³[z_i])Ã` and `Ã_iᵀ∇³[z]Ã` with its transpose. One row pass serves every
    /// axis. Along a coefficient direction `u` this is `D²H[u, e_a]`.
    pub(crate) fn timewiggle_hessian_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        coordinate: &ZetaCoordinate<'_>,
        row_weights: &[f64],
    ) -> Result<Vec<Array2<f64>>, String> {
        let frame = self.timewiggle_zeta_frame(block_states)?;
        self.sum_zeta_axes(
            &frame,
            block_states,
            ZetaReach::Axes,
            row_weights,
            |calc, row, scratch, acc| {
                let (weight, images) = (row_weights[row], calc.images.as_slice());
                let motion = self.zeta_motion(&frame, calc, row, coordinate)?;
                let fourth_w = calc.order_four_axes(&motion.w)?;
                match &motion.images {
                    None => scratch.sweep(&[(&fourth_w, images)], weight, images, images, acc),
                    Some(moved) => {
                        let third = calc.order_three_axes()?;
                        let terms: [(&[_], &[_]); 2] = [(&fourth_w, images), (&third, moved)];
                        scratch.sweep(&terms, weight, images, images, acc);
                        scratch.sweep(&[(&third, images)], weight, moved, images, acc);
                    }
                }
                Ok(())
            },
        )
    }

    /// `{D_β_a ∂²_ij H}` along every coefficient axis `a` for a pair of coordinates, under the row
    /// measure `row_weights`: the ψ-mixed third information derivatives the explicit Jeffreys
    /// curvature reads, and `D³H[u, v, e_a]` along a pair of coefficient directions. With
    /// `z_• = Ã_•e_a`, a row contributes
    /// `Ãᵀ(∇⁵[w_i, w_j, z] + ∇⁴[w_ij, z] + ∇⁴[w_j, z_i] + ∇⁴[w_i, z_j] + ∇³[z_ij])Ã`,
    /// `Ã_iᵀ(∇⁴[w_j, z] + ∇³[z_j])Ã`, `Ã_jᵀ(∇⁴[w_i, z] + ∇³[z_i])Ã`, `Ã_ijᵀ∇³[z]Ã` and
    /// `Ã_iᵀ∇³[z]Ã_j`, the last four each with its transpose.
    pub(crate) fn timewiggle_pair_hessian_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        i: &ZetaCoordinate<'_>,
        j: &ZetaCoordinate<'_>,
        row_weights: &[f64],
    ) -> Result<Vec<Array2<f64>>, String> {
        let frame = self.timewiggle_zeta_frame(block_states)?;
        let pair = self.zeta_pair(i, j)?;
        self.sum_zeta_axes(
            &frame,
            block_states,
            ZetaReach::FifthAxes,
            row_weights,
            |calc, row, scratch, acc| {
                let (weight, images) = (row_weights[row], calc.images.as_slice());
                let ZetaPairMotion { i, j, ij } = self.zeta_pair_motion(&frame, calc, row, &pair)?;
                let moved_i = i.images.as_deref();
                let moved_j = j.images.as_deref();
                let moved_ij = ij.as_ref().and_then(|ij| ij.images.as_deref());
                // A derivative of ℓ∘G is evaluated only where a motion of the images reads it.
                let third = if moved_ij.or(moved_i.and(moved_j)).is_some() {
                    calc.order_three_axes()?
                } else {
                    Vec::new()
                };
                let fourth_i = moved_j.map(|_| calc.order_four_axes(&i.w)).transpose()?;
                let fourth_j = moved_i.map(|_| calc.order_four_axes(&j.w)).transpose()?;
                let fourth_ij = ij.as_ref().map(|ij| calc.order_four_axes(&ij.w)).transpose()?;
                let fifth = calc.order_five_axes(&i.w, &j.w)?;

                let mut terms: Vec<(&[Array2<f64>], &[ZetaImage])> = vec![(fifth.as_slice(), images)];
                terms.extend(fourth_ij.as_deref().map(|fourth| (fourth, images)));
                terms.extend(fourth_j.as_deref().zip(moved_i));
                terms.extend(fourth_i.as_deref().zip(moved_j));
                terms.extend(moved_ij.map(|moved| (third.as_slice(), moved)));
                scratch.sweep(&terms, weight, images, images, acc);
                for (moved, fourth, other) in [
                    (moved_i, fourth_j.as_deref(), moved_j),
                    (moved_j, fourth_i.as_deref(), moved_i),
                ] {
                    if let (Some(moved), Some(fourth)) = (moved, fourth) {
                        let mut terms: Vec<(&[Array2<f64>], &[ZetaImage])> = vec![(fourth, images)];
                        terms.extend(other.map(|other| (third.as_slice(), other)));
                        scratch.sweep(&terms, weight, moved, images, acc);
                    }
                }
                if let Some(moved_ij) = moved_ij {
                    scratch.sweep(&[(&third, images)], weight, moved_ij, images, acc);
                }
                if let (Some(moved_i), Some(moved_j)) = (moved_i, moved_j) {
                    scratch.sweep(&[(&third, images)], weight, moved_i, moved_j, acc);
                }
                Ok(())
            },
        )
    }
}
