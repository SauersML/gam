//! The flexible survival row as one program over a jet algebra.
//!
//! The row's negative log-likelihood is
//! ```text
//! ℓ = w₀·logΦ(−η₀) − w·(1−d)·logΦ(−η₁)
//!       + w·d·[½η₁² + ½q₁² − ln χ₁ + ln D₁ − ln q̇₁ + ½ ln 2π + ½ ln 2π]
//! ```
//! with the observed indices `η₀`, `η₁` at entry and exit, `χ₁ = ∂η₁/∂a` and the density
//! normalization `D₁ = ∂F/∂a` of the exit calibration. [`flex_row_nll`] writes it once over a
//! generic [`FlexJet`], and the cell and node builders below write the calibration once.
//!
//! [`row_expansion`] runs that program on truncated Taylor polynomials ([`taylor`]): one pass over
//! a row's cells gives every derivative in its primaries, and a contraction only reads them.
//!
//! The tests check the program against finite differences that solve the moving intercept anew,
//! and its algebra against nested duals.

use super::*;
use gam_math::nested_dual::JetField;

pub(crate) mod row_expansion;
mod taylor;

pub(crate) use taylor::{FlexRowDerivatives, SharedTaylorLayout};

/// The `[f64; 5]` Faà di Bruno stack of `g(η) = logΦ(−η)` at `η`.
///
/// With `N(m) = −logΦ(m)` and `(k1,k2,k3,k4) = N′…N⁗(m)` at `m = −η`
/// (`signed_probit_neglog_derivatives_up_to_fourth`), the chain rule on
/// `g(η) = −N(−η)` gives `g′ = k1`, `g″ = −k2`, `g‴ = k3`, `g⁗ = −k4`. This is
/// the entry/exit survival stack; composing the timepoint η-jet with it
/// supplies the canonical entry/exit survival derivatives consumed by every
/// generated flex-row lowering.
#[inline]
fn surv_stack(eta: f64) -> Result<[f64; 6], String> {
    let signed_margin = -eta;
    if signed_margin != f64::INFINITY && !signed_margin.is_finite() {
        return Err(format!(
            "non-finite signed margin in exact probit derivative helper: {signed_margin}"
        ));
    }
    // `logΦ(m)` and its derivatives through the fifth from ONE Mills-ratio
    // evaluation; the first five entries are the order-four stack itself. Compose
    // with `m = -η` by flipping odd derivative orders. Only the order-five algebra
    // reads the fifth (gam#2893).
    let m_stack = gam_math::probability::normal_logcdf_derivatives_through_fifth(signed_margin);
    Ok([m_stack[0], -m_stack[1], m_stack[2], -m_stack[3], m_stack[4], -m_stack[5]])
}

/// The `[f64; 6]` Faà di Bruno stack of `ln(x)`, through the fifth derivative.
#[inline]
fn ln_stack(x: f64) -> [f64; 6] {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    [
        x.ln(),
        inv,
        -inv2,
        2.0 * inv2 * inv,
        -6.0 * inv2 * inv2,
        24.0 * inv2 * inv2 * inv,
    ]
}

/// A derivative algebra the row program runs on: [`JetField`] with a truncation order and the few
/// operations the calibration needs. The number of primaries is known only at run time.
trait FlexJet: JetField + Clone {
    /// Highest derivative order represented by this nilpotent algebra.
    /// A value-zero perturbation raised to `ORDER + 1` is identically zero, so
    /// generic Taylor-polynomial builders must stop at this exact order.
    const ORDER: usize;

    /// Scale every derivative channel by its total homogeneous order. Entry
    /// `factors[r]` applies to channels carrying exactly `r` derivatives.
    /// This is the representation-independent Euler-operator seam used by the
    /// distinguished calibration projector.
    fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self;

    /// Faà di Bruno composition with the outer function's derivatives through the
    /// fifth, `d = [f, f′, f″, f‴, f⁗, f⁽⁵⁾]`. [`JetField::compose_unary`] carries
    /// orders zero through four, every derivative an algebra of order at most four
    /// can read, so such an algebra keeps that composition and ignores `d[5]`. The
    /// order-five algebra overrides this, because its triple-seed channel reads
    /// `f⁽⁵⁾` (gam#2893).
    fn compose_unary_order5(&self, d: [f64; 6]) -> Self {
        self.compose_unary([d[0], d[1], d[2], d[3], d[4]])
    }

    /// `Σ_i w_i·x_i` over the pairs `(w_i, x_i)`, zero in `self`'s shape where there are none.
    fn combination<'a>(&self, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self
    where
        Self: 'a,
    {
        terms.fold(const_jet_like(self, 0.0), |sum, (weight, x)| sum.add(&x.scale(weight)))
    }
}

/// The flexible row's negative log-likelihood without the constant `w·d·ln 2π`, from its jets and the
/// derivative stacks of `logΦ(−η₀)` and `logΦ(−η₁)`. A term without weight is not evaluated.
fn flex_row_nll<J: FlexJet>(
    eta0: &J,
    eta1: &J,
    chi1: &J,
    d1: &J,
    q1: &J,
    qd1: &J,
    surv0: [f64; 6],
    surv1: [f64; 6],
    wi: f64,
    wi_entry: f64,
    di: f64,
) -> J {
    let mut nll = const_jet_like(eta0, 0.0);
    if wi_entry != 0.0 {
        nll = nll.add(&eta0.compose_unary_order5(surv0).scale(wi_entry));
    }
    if wi * (1.0 - di) != 0.0 {
        nll = nll.sub(&eta1.compose_unary_order5(surv1).scale(wi * (1.0 - di)));
    }
    if wi * di != 0.0 {
        let ln = |x: &J| x.compose_unary_order5(ln_stack(x.value()));
        let squares = eta1.mul(eta1).add(&q1.mul(q1)).scale(0.5);
        nll = nll.add(&squares.sub(&ln(chi1)).add(&ln(d1)).sub(&ln(qd1)).scale(wi * di));
    }
    nll
}

/// The highest numeric cell moment an order-`order` jet reads: `M_0..M_4`, each raised by the
/// `z`-degree `6·order` of the integrand's own motion.
pub(crate) const fn moment_degree(order: usize) -> usize {
    4 + 6 * order
}

fn recip<J: FlexJet>(x: &J) -> J {
    let v = x.value();
    let inv = 1.0 / v;
    let inv2 = inv * inv;
    x.compose_unary_order5([
        inv,
        -inv2,
        2.0 * inv2 * inv,
        -6.0 * inv2 * inv2,
        24.0 * inv2 * inv2 * inv,
        -120.0 * inv2 * inv2 * inv2,
    ])
}
fn exp_jet<J: FlexJet>(x: &J) -> J {
    let e = x.value().exp();
    x.compose_unary_order5([e, e, e, e, e, e])
}
fn add_const<J: FlexJet>(x: &J, c: f64) -> J {
    x.compose_unary_order5([x.value() + c, 1.0, 0.0, 0.0, 0.0, 0.0])
}

/// The calibration residual term `C·M` as a distinguished-derivative projector (gam#932):
/// `C = self` is the coefficient jet and `M = m` the moment jet.
///
/// It is not the ordinary product. The residual is `R = ∫ η e^{−q} dz = Σ_k C_k M_k`, and the
/// calibration tensors `∂_θ R = ∫ η_θ e^{−q}` force the first index onto the coefficient.
/// `M` carries the motion of `e^{−q}`, so where `C` and `M` move with the same θ a product
/// counts the shared motion of `η` twice. A term `C_A M_B` survives only where the
/// distinguished slot lies in `A`:
///
/// ```text
///   P_I(C,M) = Σ_{A⊔B=I, A≠∅}  (|A| / |I|)  C_A M_B .
/// ```
///
/// Along a scalar path this is `d^(n−1)/dt^(n−1) (C′M)`. The implementation generates it for
/// every channel as `E⁻¹((E C)M)` with the Euler operator `E`.
trait MomentTerm: FlexJet {
    fn moment_term(&self, moment: &Self) -> Self {
        // Let E be the Euler operator that multiplies every homogeneous
        // derivative channel of order j by j. For total order n=j+m,
        //
        //     E⁻¹((E C) M)
        //
        // assigns the ordinary Leibniz split C_A M_B the required
        // distinguished-slot weight j/n. The jet product supplies every
        // partition and its multiplicity; the two order maps below therefore
        // generate the complete projector for every represented order without
        // an order-specific coefficient table.
        const EULER: [f64; 6] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        const EULER_INVERSE: [f64; 6] = [0.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2];
        self.scale_homogeneous_orders(EULER)
            .mul(moment)
            .scale_homogeneous_orders(EULER_INVERSE)
    }
}

impl<J: FlexJet> MomentTerm for J {}

/// The normalization base moments `M_n = ∫_{z_L(θ)}^{z_R(θ)} zⁿ e^{−½(z² + η²)} dz`, `n = 0..4`,
/// `η = c0 + c1z + c2z² + c3z³`, as jets with all of `(c, z_L, z_R)` moving. The value channel
/// is `numeric_moments[n]` itself; an edge that is infinite or does not move is `None`.
///
/// With `t(z)` the motion of `η`, `e^{−½(η₀+t)²} = e^{−½η₀²} Σ_m (−1)^m He_m(η₀) t^m/m!`. The motion
/// has value zero, so the series is exact once it reaches the order the jet carries. The Hermite
/// factors are plain numbers and go into the numeric moments, so the only jet products are those
/// that form the coefficients of `t(z)^m`. Order `p` reads the numeric moments through
/// `M_{n+6p}`. The moving edges add [`edge_sliver_jets`].
fn base_moment_jets<J: FlexJet>(
    c: &[J; 4],
    z_left: Option<&J>,
    z_right: Option<&J>,
    numeric_moments: &[f64],
) -> [J; 5] {
    assert!(
        (1..=5).contains(&J::ORDER),
        "base_moment_jets supports exact derivative orders 1 through 5"
    );
    let required_moments = 5 + 6 * J::ORDER;
    assert!(
        numeric_moments.len() >= required_moments,
        "order-{} base-moment jet requires numeric M_0..M_{}, got only {} moments",
        J::ORDER,
        required_moments - 1,
        numeric_moments.len()
    );

    // powers[m−1][j] is the coefficient of z^j in t(z)^m.
    let motion: [J; 4] = std::array::from_fn(|k| tangent_jet(&c[k]));
    let mut powers = vec![motion.to_vec()];
    for m in 1..J::ORDER {
        let last = &powers[m - 1];
        let next = (0..last.len() + 3)
            .map(|j| {
                let zero = const_jet_like(&c[0], 0.0);
                (j.saturating_sub(last.len() - 1)..=j.min(3))
                    .fold(zero, |sum, k| sum.add(&last[j - k].mul(&motion[k])))
            })
            .collect();
        powers.push(next);
    }

    // hermite[m] holds the coefficients in z of (−1)^m He_m(η₀(z))/m!, from
    // He_m = η₀·He_{m−1} − (m−1)·He_{m−2}.
    let mut hermite = vec![vec![1.0]];
    for m in 1..=J::ORDER {
        let mut next = vec![0.0; 3 * m + 1];
        for (i, value) in hermite[m - 1].iter().enumerate() {
            for (k, coefficient) in c.iter().enumerate() {
                next[i + k] -= coefficient.value() * value / m as f64;
            }
        }
        if m >= 2 {
            for (i, value) in hermite[m - 2].iter().enumerate() {
                next[i] -= value / m as f64;
            }
        }
        hermite.push(next);
    }

    let mut moments: [J; 5] = std::array::from_fn(|n| {
        let interior = powers.iter().zip(&hermite[1..]).flat_map(|(power, hermite)| {
            power.iter().enumerate().map(move |(j, coefficient)| {
                let shifted = hermite.iter().zip(&numeric_moments[n + j..]);
                (shifted.map(|(h, moment)| h * moment).sum::<f64>(), coefficient)
            })
        });
        c[0].combination(interior).with_value(numeric_moments[n])
    });
    for (edge, sign) in [(z_right, 1.0), (z_left, -1.0)] {
        if let Some(edge) = edge {
            for (moment, sliver) in moments.iter_mut().zip(edge_sliver_jets(c, edge)) {
                *moment = moment.add(&sliver.scale(sign));
            }
        }
    }
    moments
}

/// The moving-edge slivers `∫_{z_E0}^{z_E(θ)} zⁿ e^{−q(z,θ)} dz`, `n = 0..4`, `q = ½(z² + η²)`, as
/// jets with value zero.
///
/// With `z = z_E0 + s` the density is a power series in `s`, `e^{−q} = Σ_j w_j s^j`, and
/// `(z_E0 + s)ⁿ` a polynomial, so each sliver is a numeric combination of the products
/// `w_j·δ^k`, `k > j`, of the edge's motion `δ = z_E − z_E0`. They end at the order the jet
/// carries, because the next power of `δ` vanishes, and all five slivers share them. `w_j` reads
/// the moving coefficients, so the products hold every coefficient-by-edge cross term, and
/// nothing divides by the edge, so the slivers are regular at `z_E0 = 0`.
fn edge_sliver_jets<J: FlexJet>(c: &[J; 4], z_e: &J) -> [J; 5] {
    const BINOMIAL: [[f64; 5]; 5] = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 3.0, 1.0, 0.0],
        [1.0, 4.0, 6.0, 4.0, 1.0],
    ];
    let z0 = z_e.value();
    // C(n,i)·z_E0^{n−i}, the coefficient of s^i in (z_E0 + s)ⁿ.
    let shift = |n: usize, i: usize| BINOMIAL[n][i] * z0.powi((n - i) as i32);
    let eta: [J; 4] =
        std::array::from_fn(|i| z_e.combination((i..4).map(|k| (shift(k, i), &c[k]))));
    // The coefficients of −q in s.
    let square = [z0 * z0, 2.0 * z0, 1.0, 0.0, 0.0];
    let exponent: Vec<J> = (0..J::ORDER)
        .map(|j| {
            (j.saturating_sub(3)..=j / 2).fold(const_jet_like(z_e, -0.5 * square[j]), |sum, i| {
                let share = if 2 * i == j { -0.5 } else { -1.0 };
                sum.add(&eta[i].mul(&eta[j - i]).scale(share))
            })
        })
        .collect();
    // j·w_j = Σ_{i=1..j} i·exponent_i·w_{j−i}, the series of w' = −q'·w.
    let mut density = vec![exp_jet(&exponent[0])];
    for j in 1..J::ORDER {
        let next = (1..=j).fold(const_jet_like(z_e, 0.0), |sum, i| {
            sum.add(&exponent[i].mul(&density[j - i]).scale(i as f64 / j as f64))
        });
        density.push(next);
    }
    let mut delta = vec![tangent_jet(z_e)];
    for k in 1..J::ORDER {
        delta.push(delta[k - 1].mul(&delta[0]));
    }
    let products: Vec<(usize, usize, J)> = (0..J::ORDER)
        .flat_map(|j| (j + 1..=J::ORDER).map(move |k| (j, k)))
        .map(|(j, k)| (k - j - 1, k, density[j].mul(&delta[k - 1])))
        .collect();
    std::array::from_fn(|n| {
        z_e.combination(
            products
                .iter()
                .filter(|(i, _, _)| *i <= n)
                .map(|(i, k, product)| (shift(n, *i) / *k as f64, product)),
        )
    })
}

/// A value-zero "tangent" jet `x_jet − x.value()`: value 0, derivative channels
/// preserved. Used as the perturbation argument of the bivariate Taylor below.
#[inline]
fn tangent_jet<J: FlexJet>(x: &J) -> J {
    x.with_value(0.0)
}

/// A constant jet (value `v`, all derivative channels zero), shaped like
/// `template` (so it carries the right runtime primary count).
#[inline]
fn const_jet_like<J: FlexJet>(template: &J, v: f64) -> J {
    template.constant_like(v)
}

/// A cell of the calibration: its positive coefficients, fixed partials, edges and numeric moments,
/// borrowed from the cached partition.
struct CalibrationCellJetInputs<'a> {
    base_pos_coeffs: [f64; 4],
    fixed: &'a DenestedCellPrimaryFixedPartials,
    cell_left: f64,
    cell_right: f64,
    left_edge: crate::cubic_cell_kernel::PartitionEdge,
    right_edge: crate::cubic_cell_kernel::PartitionEdge,
    numeric_moments: &'a [f64],
}

/// A timepoint's calibration measure as the jet builders read it: the Gaussian
/// law's cells, or a declared finite law's nodes and the probit scale `s` their
/// index carries (gam#2948).
enum CalibrationJetInputs<'a> {
    Cells(Vec<CalibrationCellJetInputs<'a>>),
    Law {
        nodes: &'a [CachedLawNode],
        scale: f64,
    },
}

/// `U = a + b·u_k` at one node of a declared finite law, as a jet through the
/// intercept and the slope.
fn law_node_argument_jet<J: FlexJet>(a_jet: &J, b_jet: &J, node: &CachedLawNode) -> J {
    a_jet.add(&b_jet.scale(node.node))
}

/// The de-nested index `η_k = s·(U + b·h(u_k) + w(U))` at one node of a declared
/// finite law, as a jet (gam#2948). The score warp `h = Σ_j β_h,j H_j` is read at
/// the fixed node and the link deviation `w = Σ_j β_w,j W_j` at `U`; each basis
/// function enters linearly in its own coefficient, and `w` is one cubic on the
/// span holding `U`, so composing its derivative stack with `U` is exact at every
/// order.
fn law_node_eta_jet<J: FlexJet>(
    argument: &J,
    b_jet: &J,
    du: &[J],
    node: &CachedLawNode,
    scale: f64,
) -> J {
    let mut eta = argument.clone();
    if node.score_value != 0.0 || !node.score_basis.is_empty() {
        let mut score = const_jet_like(argument, node.score_value);
        for &(axis, value) in &node.score_basis {
            score = score.add(&du[axis].scale(value));
        }
        eta = eta.add(&b_jet.mul(&score));
    }
    let [w0, w1, w2, w3] = node.link_stack;
    if node.link_stack != [0.0; 4] {
        eta = eta.add(&argument.compose_unary_order5([w0, w1, w2, w3, 0.0, 0.0]));
    }
    for &(axis, [c0, c1, c2, c3]) in &node.link_basis {
        eta = eta.add(&du[axis].mul(&argument.compose_unary_order5([c0, c1, c2, c3, 0.0, 0.0])));
    }
    eta.scale(scale)
}

/// `χ_k = ∂η_k/∂a = s·(1 + w′(U))` at one node of a declared finite law, as a jet.
fn law_node_chi_jet<J: FlexJet>(
    argument: &J,
    du: &[J],
    node: &CachedLawNode,
    scale: f64,
) -> J {
    let [_, w1, w2, w3] = node.link_stack;
    let mut chi = add_const(
        &argument.compose_unary_order5([w1, w2, w3, 0.0, 0.0, 0.0]),
        1.0,
    );
    for &(axis, [_, c1, c2, c3]) in &node.link_basis {
        chi = chi.add(&du[axis].mul(&argument.compose_unary_order5([c1, c2, c3, 0.0, 0.0, 0.0])));
    }
    chi.scale(scale)
}

/// `φ`'s derivative stack at `x`: `φ⁽ⁿ⁾(x) = (−1)ⁿ Heₙ(x) φ(x)` through `n = 5`.
fn normal_pdf_stack(x: f64) -> [f64; 6] {
    let phi = crate::probability::normal_pdf(x);
    let x2 = x * x;
    [
        phi,
        -x * phi,
        (x2 - 1.0) * phi,
        -x * (x2 - 3.0) * phi,
        (x2 * x2 - 6.0 * x2 + 3.0) * phi,
        -x * (x2 * x2 - 10.0 * x2 + 15.0) * phi,
    ]
}

/// `Φ`'s derivative stack at `x` with its value channel zeroed.
fn normal_cdf_tangent_stack(x: f64) -> [f64; 6] {
    let [d1, d2, d3, d4, d5, _] = normal_pdf_stack(x);
    [0.0, d1, d2, d3, d4, d5]
}

/// A cell edge that moves with the intercept and the slope, `z = (τ − a)/b`, as a jet; `None` for
/// an infinite edge and for one that is fixed.
fn cell_edge_jet<J: FlexJet>(
    a_jet: &J,
    b_jet: &J,
    edge: crate::cubic_cell_kernel::PartitionEdge,
    z_value: f64,
) -> Option<J> {
    match edge {
        crate::cubic_cell_kernel::PartitionEdge::Crossing { tau } if z_value.is_finite() => {
            Some(const_jet_like(a_jet, tau).sub(a_jet).mul(&recip(b_jet)))
        }
        crate::cubic_cell_kernel::PartitionEdge::Crossing { .. }
        | crate::cubic_cell_kernel::PartitionEdge::Fixed(_) => None,
    }
}

/// The monomials `da, db, da², da·db, db², da³, da²·db, da·db², db³` of the intercept and slope
/// motions, through the order the jet carries. Their total degrees are [`AB_DEGREES`].
fn ab_monomials<J: FlexJet>(da: &J, db: &J) -> Vec<J> {
    let mut all = vec![da.clone(), db.clone()];
    if J::ORDER >= 2 {
        let [aa, ab, bb] = [da.mul(da), da.mul(db), db.mul(db)];
        if J::ORDER >= 3 {
            let cubes = [aa.mul(da), aa.mul(db), bb.mul(da), bb.mul(db)];
            all.extend([aa, ab, bb].into_iter().chain(cubes));
        } else {
            all.extend([aa, ab, bb]);
        }
    }
    all
}

const AB_DEGREES: [usize; 9] = [1, 1, 2, 2, 2, 3, 3, 3, 3];

/// One monomial's factor `constant + weight·Σ_{u≠g} linear[u][k]·du[u]` in [`ab_series`].
type AbTerm<'a> = (f64, f64, &'a Vec<[f64; 4]>);

/// The Taylor series of a cell coefficient in the intercept, the slope and the other primaries:
/// `Σ_m ab_m·(constant_m + weight_m·Σ_{u≠g} linear_m[u][k]·du[u])`, `terms[0]` with `ab_0 = 1` and
/// the others with [`ab_monomials`] in order.
///
/// A cell coefficient is linear in every primary other than the slope. So the primaries enter
/// through one affine form per monomial, and the number of jet products does not grow with the
/// number of primaries. The forms have value zero; at the monomials of the highest degree the
/// jet carries, only the constant is left.
fn ab_series<J: FlexJet>(
    ab: &[J],
    du: &[J],
    g_axis: usize,
    k: usize,
    terms: &[AbTerm<'_>],
) -> J {
    let moves = |linear: &[[f64; 4]]| {
        linear.iter().enumerate().any(|(u, coefficient)| u != g_axis && coefficient[k] != 0.0)
    };
    let factor = |&(constant, weight, linear): &AbTerm<'_>| {
        ab[0]
            .combination(
                linear
                    .iter()
                    .zip(du)
                    .enumerate()
                    .filter(|(u, (coefficient, _))| *u != g_axis && coefficient[k] != 0.0)
                    .map(|(_, (coefficient, primary))| (weight * coefficient[k], primary)),
            )
            .with_value(constant)
    };
    let mut sum = factor(&terms[0]);
    let mut constants = Vec::with_capacity(ab.len());
    for ((monomial, degree), term) in ab.iter().zip(AB_DEGREES).zip(&terms[1..]) {
        if degree < J::ORDER && moves(term.2) {
            sum = sum.add(&monomial.mul(&factor(term)));
        } else {
            constants.push((term.0, monomial));
        }
    }
    sum.add(&ab[0].combination(constants.into_iter()))
}

/// The de-nested cell coefficients `c_k(a, θ)`, `k = 0..4`, as jets, from the partials in
/// `DenestedCellPrimaryFixedPartials`: `coeff_u[u]` is `∂c/∂u` and `coeff_au`, `coeff_bbu` and so
/// on its derivatives in the intercept `a` and the slope `b`. At the slope's own axis those
/// fields hold `∂c/∂b`, `∂²c/∂a∂b`, `∂³c/∂b³`, so they go into the constants, each with the
/// factorials of its own powers.
fn cell_coeff_jets<J: FlexJet>(
    base_c: [f64; 4],
    fixed: &DenestedCellPrimaryFixedPartials,
    g_axis: usize,
    ab: &[J],
    du: &[J],
) -> [J; 4] {
    let (f, g) = (fixed, g_axis);
    std::array::from_fn(|k| {
        ab_series(
            ab,
            du,
            g,
            k,
            &[
                (base_c[k], 1.0, &f.coeff_u),
                (f.dc_da[k], 1.0, &f.coeff_au),
                (f.coeff_u[g][k], 1.0, &f.coeff_bu),
                (0.5 * f.dc_daa[k], 0.5, &f.coeff_aau),
                (f.coeff_au[g][k], 1.0, &f.coeff_abu),
                (0.5 * f.coeff_bu[g][k], 0.5, &f.coeff_bbu),
                (f.dc_daaa[k] / 6.0, 1.0 / 6.0, &f.coeff_aaau),
                (0.5 * f.coeff_aau[g][k], 0.5, &f.coeff_aabu),
                (0.5 * f.coeff_abu[g][k], 0.5, &f.coeff_abbu),
                (f.coeff_bbu[g][k] / 6.0, 1.0 / 6.0, &f.coeff_bbbu),
            ],
        )
    })
}

/// The coefficients of `χ = ∂η/∂a` as jets: the derivative in `a` of [`cell_coeff_jets`]' series.
fn cell_chi_poly_jets<J: FlexJet>(
    fixed: &DenestedCellPrimaryFixedPartials,
    g_axis: usize,
    ab: &[J],
    du: &[J],
) -> [J; 4] {
    let (f, g) = (fixed, g_axis);
    std::array::from_fn(|k| {
        ab_series(
            ab,
            du,
            g,
            k,
            &[
                (f.dc_da[k], 1.0, &f.coeff_au),
                (f.dc_daa[k], 1.0, &f.coeff_aau),
                (f.coeff_au[g][k], 1.0, &f.coeff_abu),
                (0.5 * f.dc_daaa[k], 0.5, &f.coeff_aaau),
                (f.coeff_aau[g][k], 1.0, &f.coeff_aabu),
                (0.5 * f.coeff_abu[g][k], 0.5, &f.coeff_abbu),
            ],
        )
    })
}

/// Evaluate a 4-coefficient cell polynomial jet `Σ_k coeff_jet[k]·z^k` at the
/// fixed observation point `z` (the jet image of `eval_coeff4_at`).
#[inline]
fn eval_coeff_jet_at<J: FlexJet>(coeff_jet: &[J; 4], z: f64) -> J {
    let mut zk = 1.0;
    let mut acc = const_jet_like(&coeff_jet[0], 0.0);
    for c in coeff_jet.iter() {
        acc = acc.add(&c.scale(zk));
        zk *= z;
    }
    acc
}

/// The calibration a cached partition describes: its cells, or the nodes of a declared finite law
/// (gam#2948).
fn calibration_from_cached(cached: &CachedPartitionCells) -> CalibrationJetInputs<'_> {
    match cached {
        CachedPartitionCells::Gaussian(cells) => CalibrationJetInputs::Cells(
            cells
                .iter()
                .map(|entry| {
                    let cell = entry.partition_cell.cell;
                    CalibrationCellJetInputs {
                        base_pos_coeffs: [cell.c0, cell.c1, cell.c2, cell.c3],
                        fixed: &entry.fixed,
                        cell_left: cell.left,
                        cell_right: cell.right,
                        left_edge: entry.partition_cell.left_edge,
                        right_edge: entry.partition_cell.right_edge,
                        numeric_moments: entry.state.moments.as_slice(),
                    }
                })
                .collect(),
        ),
        CachedPartitionCells::Law { nodes, scale } => CalibrationJetInputs::Law {
            nodes,
            scale: *scale,
        },
    }
}

/// The OBSERVED-point coefficient + per-primary fixed-partial pack for the generic
/// builder — the observed-point analogue of `denested_cell_primary_fixed_partials`
/// (the calibration cells' pack). Returns `(obs_coeff, obs_fixed)` where:
///   - the `(a,b)` columns (the `g` slope axis) come from `observed_denested_cell
///     _partials` (`coeff_u[g]=dc_db`, `coeff_au[g]=dc_dab`, `coeff_bu[g]=dc_dbb`,
///     `coeff_aau[g]=dc_daab`, `coeff_abu[g]=dc_dabb`, `coeff_bbu[g]=dc_dbbb`),
///   - the score-warp `h` columns from `observed_score_basis_coefficients` at
///     `z_obs` (`coeff_u[h]=b·H(z_obs)`, `coeff_bu[h]=H(z_obs)`; a-independent, so
///     every `a`-cross column is zero),
///   - the link-dev `w` columns from `link_basis_cell_coefficients` at `u_obs`
///     (`coeff_u[w]`) and its first/second/third `(a,b)` partials.
/// Feeding this to `cell_coeff_jets`/`cell_chi_poly_jets` builds the observed
/// `eta`/`chi` as multivariate jets over g/h/w to ALL orders — the same machinery
/// the calibration cells / D path use. `scale` = the probit-frailty scale.
fn observed_fixed_for(
    family: &SurvivalMarginalSlopeFamily,
    primary: &FlexPrimarySlices,
    row: usize,
    a: f64,
    b: f64,
    beta_h: Option<&Array1<f64>>,
    beta_w: Option<&Array1<f64>>,
) -> Result<([f64; 4], DenestedCellPrimaryFixedPartials), String> {
    let r = primary.total;
    let scale = family.probit_frailty_scale();
    let z_obs = family.observed_score_projection(row);
    let u_obs = a + b * z_obs;
    let obs = family.observed_denested_cell_partials(row, a, b, beta_h, beta_w)?;

    let mut coeff_u = vec![[0.0; 4]; r];
    let mut coeff_au = vec![[0.0; 4]; r];
    let mut coeff_bu = vec![[0.0; 4]; r];
    let mut coeff_aau = vec![[0.0; 4]; r];
    let mut coeff_abu = vec![[0.0; 4]; r];
    let mut coeff_bbu = vec![[0.0; 4]; r];
    let mut coeff_aaau = vec![[0.0; 4]; r];
    let mut coeff_aabu = vec![[0.0; 4]; r];
    let mut coeff_abbu = vec![[0.0; 4]; r];
    let mut coeff_bbbu = vec![[0.0; 4]; r];

    // g (slope) axis = the observed (a,b) pack columns.
    coeff_u[primary.g] = obs.dc_db;
    coeff_au[primary.g] = obs.dc_dab;
    coeff_bu[primary.g] = obs.dc_dbb;
    coeff_aau[primary.g] = obs.dc_daab;
    coeff_abu[primary.g] = obs.dc_dabb;
    coeff_bbu[primary.g] = obs.dc_dbbb;

    // h (score-warp) axis: `coeff_h(z_obs) = b·H(z_obs)` — linear in b, a-free.
    if let Some(h_range) = primary.h.as_ref().filter(|_| family.score_warp.is_some()) {
        for local_idx in 0..h_range.len() {
            let idx = h_range.start + local_idx;
            coeff_u[idx] = scale_coeff4(
                family.observed_score_basis_coefficients(row, local_idx, z_obs, b)?,
                scale,
            );
            coeff_bu[idx] = scale_coeff4(
                family.observed_score_basis_coefficients(row, local_idx, z_obs, 1.0)?,
                scale,
            );
        }
    }

    // w (link-dev) axis: `coeff_w = link_basis(u_obs, a, b)` + its (a,b) partials.
    if let (Some(w_range), Some(runtime)) = (primary.w.as_ref(), family.link_dev.as_ref()) {
        for local_idx in 0..w_range.len() {
            let span = runtime.basis_cubic_at(local_idx, u_obs)?;
            let idx = w_range.start + local_idx;
            coeff_u[idx] = scale_coeff4(
                exact_kernel::link_basis_cell_coefficients(span, a, b),
                scale,
            );
            let (dc_aw, dc_bw) = exact_kernel::link_basis_cell_coefficient_partials(span, a, b);
            let (dc_aaw, dc_abw, dc_bbw) =
                exact_kernel::link_basis_cell_second_partials(span, a, b);
            let (dc_aaaw, dc_aabw, dc_abbw, dc_bbbw) =
                exact_kernel::link_basis_cell_third_partials(span);
            coeff_au[idx] = scale_coeff4(dc_aw, scale);
            coeff_bu[idx] = scale_coeff4(dc_bw, scale);
            coeff_aau[idx] = scale_coeff4(dc_aaw, scale);
            coeff_abu[idx] = scale_coeff4(dc_abw, scale);
            coeff_bbu[idx] = scale_coeff4(dc_bbw, scale);
            coeff_aaau[idx] = scale_coeff4(dc_aaaw, scale);
            coeff_aabu[idx] = scale_coeff4(dc_aabw, scale);
            coeff_abbu[idx] = scale_coeff4(dc_abbw, scale);
            coeff_bbbu[idx] = scale_coeff4(dc_bbbw, scale);
        }
    }

    let fixed = DenestedCellPrimaryFixedPartials {
        dc_da: obs.dc_da,
        dc_daa: obs.dc_daa,
        dc_daaa: obs.dc_daaa,
        coeff_u,
        coeff_au,
        coeff_bu,
        coeff_aau,
        coeff_abu,
        coeff_bbu,
        coeff_aaau,
        coeff_aabu,
        coeff_abbu,
        coeff_bbbu,
    };
    Ok((obs.coeff, fixed))
}

#[cfg(test)]
mod moment_engine_tests {
    use super::*;
    use crate::cubic_cell_kernel::DenestedCubicCell;
    use crate::marginal_slope_shared::eval_coeff4_at;
    use super::row_expansion::FlexRowPoint;
    use super::taylor::Taylor;
    use gam_math::nested_dual::Dual2;

    impl FlexJet for f64 {
        const ORDER: usize = 0;

        fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self {
            factors[0] * self
        }
    }

    /// One more direction, through its second derivative, on any algebra: an independent carrier of
    /// the same programs. The channel `g` holds one derivative beside its inner ones, and `h` two.
    impl<J: FlexJet> FlexJet for Dual2<J> {
        const ORDER: usize = J::ORDER + 2;

        fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self {
            let shifted = |by: usize| {
                std::array::from_fn(|order| factors.get(order + by).copied().unwrap_or(0.0))
            };
            Self {
                v: self.v.scale_homogeneous_orders(shifted(0)),
                g: self.g.scale_homogeneous_orders(shifted(1)),
                h: self.h.scale_homogeneous_orders(shifted(2)),
            }
        }
    }

    /// `value + velocity·θ`.
    fn moving(value: f64, velocity: f64) -> Dual2<f64> {
        Dual2 { v: value, g: velocity, h: 0.0 }
    }

    #[test]
    fn moving_edge_monomial_flux_is_regular_at_zero_all_orders_932() {
        // With eta=0 the integrand is z^n exp(-z²/2). Its first three
        // derivatives are independent Hermite-polynomial witnesses for the
        // sliver's derivatives through fourth order. Two nested second-order
        // axes also check every mixed channel, not only the top derivative.
        for z in [0.0_f64, 1e-120, -1e-120, 0.25, -0.7] {
            let edge = Dual2 { v: moving(z, 1.0), g: moving(1.0, 0.0), h: moving(0.0, 0.0) };
            let coefficients = std::array::from_fn(|_| const_jet_like(&edge, 0.0));
            for (n, flux) in (0_i32..).zip(edge_sliver_jets(&coefficients, &edge)) {
                let weight = (-0.5 * z * z).exp();
                let leading = |order: i32| {
                    if n < order {
                        0.0
                    } else {
                        (0..order).fold(1.0, |value, k| value * (n - k) as f64) * z.powi(n - order)
                    }
                };
                let expected = [
                    z.powi(n) * weight,
                    (leading(1) - z.powi(n + 1)) * weight,
                    (leading(2) - (2 * n + 1) as f64 * z.powi(n) + z.powi(n + 2)) * weight,
                    (leading(3) - 3.0 * n as f64 * leading(1) + (3 * n + 3) as f64 * z.powi(n + 1)
                        - z.powi(n + 3))
                        * weight,
                ];
                for (actual, wanted) in [
                    (flux.v.v, 0.0),
                    (flux.v.g, expected[0]),
                    (flux.v.h, expected[1]),
                    (flux.g.v, expected[0]),
                    (flux.g.g, expected[1]),
                    (flux.g.h, expected[2]),
                    (flux.h.v, expected[1]),
                    (flux.h.g, expected[2]),
                    (flux.h.h, expected[3]),
                ] {
                    let tolerance = 128.0 * f64::EPSILON * (1.0 + wanted.abs());
                    assert!(
                        actual.is_finite() && (actual - wanted).abs() <= tolerance,
                        "n={n}, z={z}: actual={actual}, expected={wanted}, bound={tolerance}"
                    );
                }
            }
        }
    }

    // ── §B moment engine: the de-nested cell moments over a FlexJet ─────────────
    //
    // #932 Item 2 (doc §D). The per-cell moments `M_n = ∫_{z_L}^{z_R} z^n e^{−q(z)} dz`
    // (sextic `q`, no closed antiderivative) satisfy the raising recurrence
    //   `M_{n+5} = (n·M_{n−1} − Σ_{j=0}^{4} d[j]·M_{n+j} − b_n) / d[5]`,
    // with `d = q'(z)` coefficients and boundary term
    // `b_n = z_R^n e^{−q(z_R)} − z_L^n e^{−q(z_L)}` — so it ports to ANY `FlexJet`
    // scalar verbatim. Carrying the cell coefficients `c0..c3` and the (moving) edges
    // `z_L,z_R` as jets propagates the moments' θ-derivatives mechanically: the
    // `Σ d[j]·M_{n+j}` term is the interior coefficient sensitivity and the boundary
    // term `b_n` is exactly the §D moving-boundary flux (its edge-jet derivatives are
    // the Leibniz `[z^n e^{−q}·z_edge']` contributions the hand `directional` path
    // assembles by hand). The base moments `M_0..M_4` (the normalization integrals)
    // arrive as jets from the cell evaluator — those carry the only transcendental
    // (erf/series) content; the algebra owns the rest.

    /// #932 item-2 Phase B-base: `base_moment_jets` must carry the exact
    /// θ-derivatives of the normalization base moments `M_0..M_4`, interior
    /// `e^{−Δq}` closure and moving-edge sliver together, at every order it
    /// supports (one through five), on smooth one-parameter cell families
    /// `c_k(θ) = c_k0 + θ·dc_k`, `z_{L,R}(θ) = z0 + θ·v`.
    ///
    /// The oracle shares neither the jet algebra, the `e^{−Δq}` closure nor the
    /// edge sliver with production. Substituting `z = z_L(θ) + t·(z_R(θ) − z_L(θ))`
    /// fixes the limits, so no boundary term exists:
    /// `M_n(θ) = ∫₀¹ (z_R − z_L)·zⁿ·e^{−q(z(t,θ),θ)} dt`. At each node the integrand
    /// is the exponential of a polynomial in θ, so a truncated Taylor series in θ
    /// (Cauchy products and the `exp` recurrence) carries it exactly through the
    /// fifth coefficient, and `d^k M_n/dθ^k = k!·[θ^k] M_n`. A test-local
    /// Gauss–Legendre rule integrates each coefficient, and a rule of twice the
    /// nodes must agree with it to a thousandth of the comparison bar.
    ///
    /// The semi-infinite tail cell is affine, as production requires of every
    /// tail, and passes `right_finite = false`; the oracle integrates it to
    /// `z = 14`, where `z⁴e^{−z²/2}` is below 1e-37. The bar is
    /// `1e-10·(1 + |oracle|)`. It replaced finite-difference bars of 1e-5 and 2e-4
    /// that covered only the first two orders of one cell. Every run prints each
    /// order's worst error over the bar before asserting. Corrupting the left
    /// edge's velocity by one part per million must break the bar at every
    /// derivative order.
    #[test]
    fn base_moment_jets_match_exact_theta_derivatives_through_order_five_932() {
        use crate::cubic_cell_kernel::evaluate_cell_moments;

        struct MomentFixture {
            label: &'static str,
            c: [f64; 4],
            dc: [f64; 4],
            left: f64,
            left_velocity: f64,
            right: f64,
            right_velocity: f64,
            right_finite: bool,
        }

        // A truncated Taylor series in θ through the fifth coefficient.
        #[derive(Clone, Copy)]
        struct ThetaSeries([f64; 6]);

        impl ThetaSeries {
            fn linear(value: f64, velocity: f64) -> Self {
                ThetaSeries([value, velocity, 0.0, 0.0, 0.0, 0.0])
            }

            fn add(self, other: Self) -> Self {
                ThetaSeries(std::array::from_fn(|k| self.0[k] + other.0[k]))
            }

            fn scale(self, factor: f64) -> Self {
                ThetaSeries(self.0.map(|coefficient| factor * coefficient))
            }

            fn mul(self, other: Self) -> Self {
                ThetaSeries(std::array::from_fn(|k| {
                    (0..=k).map(|j| self.0[j] * other.0[k - j]).sum::<f64>()
                }))
            }

            // `b = e^a` through `k·b_k = Σ_{j=1..k} j·a_j·b_{k−j}`.
            fn exp(self) -> Self {
                let mut out = [self.0[0].exp(), 0.0, 0.0, 0.0, 0.0, 0.0];
                for k in 1..6 {
                    let next = (1..=k)
                        .map(|j| j as f64 * self.0[j] * out[k - j])
                        .sum::<f64>()
                        / k as f64;
                    out[k] = next;
                }
                ThetaSeries(out)
            }
        }

        // The `nodes`-point Gauss–Legendre rule on `[0, 1]`, by Newton iteration
        // on `P_nodes` from the Tricomi starting points.
        fn unit_gauss_legendre(nodes: usize) -> Vec<(f64, f64)> {
            let legendre = |x: f64| {
                let (mut previous, mut current) = (1.0_f64, x);
                for k in 2..=nodes {
                    let next = ((2 * k - 1) as f64 * x * current - (k - 1) as f64 * previous)
                        / k as f64;
                    previous = current;
                    current = next;
                }
                (current, nodes as f64 * (x * current - previous) / (x * x - 1.0))
            };
            (0..nodes)
                .map(|i| {
                    let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (nodes as f64 + 0.5))
                        .cos();
                    for _ in 0..12 {
                        let (value, slope) = legendre(x);
                        x -= value / slope;
                    }
                    let slope = legendre(x).1;
                    (0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope))
                })
                .collect()
        }

        // `[θ^k] M_n(θ)` for `n = 0..=4` and `k = 0..=5` on one rule.
        fn oracle_coefficients(fixture: &MomentFixture, rule: &[(f64, f64)]) -> [[f64; 6]; 5] {
            let left = ThetaSeries::linear(fixture.left, fixture.left_velocity);
            let right = ThetaSeries::linear(fixture.right, fixture.right_velocity);
            let width = right.add(left.scale(-1.0));
            let c: [ThetaSeries; 4] =
                std::array::from_fn(|k| ThetaSeries::linear(fixture.c[k], fixture.dc[k]));
            let mut sums = [[0.0_f64; 6]; 5];
            for &(t, weight) in rule {
                let z = left.add(width.scale(t));
                let eta = c[3].mul(z).add(c[2]).mul(z).add(c[1]).mul(z).add(c[0]);
                let mut integrand = z.mul(z).add(eta.mul(eta)).scale(-0.5).exp().mul(width);
                for moment in &mut sums {
                    for (sum, coefficient) in moment.iter_mut().zip(integrand.0) {
                        *sum += weight * coefficient;
                    }
                    integrand = integrand.mul(z);
                }
            }
            sums
        }

        // `d^k M_n/dθ^k` for `k = 0..=5`, one row per order.
        fn production_derivatives(
            fixture: &MomentFixture,
            numeric: &[f64],
            left_velocity: f64,
        ) -> [[f64; 5]; 6] {
            let layout = SharedTaylorLayout::default().through(5, 1).expect("layout");
            let theta = Taylor::<5>::variable(&layout, 1, 0, 0.0);
            let linear = |value: f64, velocity: f64| theta.scale(velocity).with_value(value);
            let moments = base_moment_jets(
                &std::array::from_fn(|k| linear(fixture.c[k], fixture.dc[k])),
                Some(&linear(fixture.left, left_velocity)),
                fixture
                    .right_finite
                    .then(|| linear(fixture.right, fixture.right_velocity))
                    .as_ref(),
                numeric,
            );
            let along = Array1::from(vec![1.0]);
            let rows = moments.map(|moment| {
                let row = FlexRowDerivatives::new(&layout, &moment);
                [
                    row.value(),
                    row.gradient()[0],
                    row.hessian()[[0, 0]],
                    row.third(&along)[[0, 0]],
                    row.fourth(&along, &along)[[0, 0]],
                    row.fifth_axes(&along, &along)[0][[0, 0]],
                ]
            });
            std::array::from_fn(|order| std::array::from_fn(|n| rows[n][order]))
        }

        // `f64::max` would drop a NaN ratio; this keeps it, so the bar refuses it.
        fn raise(slot: &mut f64, ratio: f64) {
            if !(ratio <= *slot) {
                *slot = ratio;
            }
        }

        let fixtures = [
            MomentFixture {
                label: "sextic_wide",
                c: [0.25, -0.35, 0.4, 0.15],
                dc: [0.13, 0.21, -0.17, 0.09],
                left: -1.2,
                left_velocity: -0.23,
                right: 1.7,
                right_velocity: 0.31,
                right_finite: true,
            },
            MomentFixture {
                label: "quartic_knot",
                c: [-0.6, 0.8, -0.3, 0.0],
                dc: [0.4, -0.25, 0.11, 0.0],
                left: 0.35,
                left_velocity: 0.05,
                right: 0.9,
                right_velocity: -0.08,
                right_finite: true,
            },
            MomentFixture {
                label: "sextic_narrow_steep",
                c: [1.1, -1.4, 0.9, -0.7],
                dc: [-0.3, 0.5, 0.2, 0.35],
                left: -0.45,
                left_velocity: 0.12,
                right: -0.1,
                right_velocity: 0.02,
                right_finite: true,
            },
            MomentFixture {
                label: "affine_right_tail",
                c: [0.2, 0.6, 0.0, 0.0],
                dc: [0.21, 0.18, 0.05, -0.03],
                left: 0.8,
                left_velocity: -0.15,
                right: 14.0,
                right_velocity: 0.0,
                right_finite: false,
            },
        ];
        let coarse_rule = unit_gauss_legendre(96);
        let fine_rule = unit_gauss_legendre(192);
        let factorials = [1.0_f64, 1.0, 2.0, 6.0, 24.0, 120.0];
        for fixture in &fixtures {
            let cell = DenestedCubicCell {
                left: fixture.left,
                right: if fixture.right_finite {
                    fixture.right
                } else {
                    f64::INFINITY
                },
                c0: fixture.c[0],
                c1: fixture.c[1],
                c2: fixture.c[2],
                c3: fixture.c[3],
            };
            // An order-five jet of `M_4` reads the numeric moments through `M_34`.
            let numeric = evaluate_cell_moments(cell, 34)
                .expect("numeric cell moments")
                .moments
                .into_vec();
            let coarse = oracle_coefficients(fixture, &coarse_rule);
            let fine = oracle_coefficients(fixture, &fine_rule);
            let production = production_derivatives(fixture, &numeric, fixture.left_velocity);
            let corrupted =
                production_derivatives(fixture, &numeric, fixture.left_velocity * (1.0 + 1e-6));
            let mut worst = [0.0_f64; 6];
            let mut corrupted_worst = [0.0_f64; 6];
            let mut quadrature_gap = [0.0_f64; 6];
            for order in 0..6 {
                for n in 0..5 {
                    let oracle = factorials[order] * fine[n][order];
                    let bar = 1e-10 * (1.0 + oracle.abs());
                    raise(
                        &mut quadrature_gap[order],
                        (factorials[order] * coarse[n][order] - oracle).abs() / (1e-3 * bar),
                    );
                    raise(&mut worst[order], (production[order][n] - oracle).abs() / bar);
                    raise(
                        &mut corrupted_worst[order],
                        (corrupted[order][n] - oracle).abs() / bar,
                    );
                }
                eprintln!(
                    "BASE-MOMENT-JETS-932 {} order={order} worst_error_over_bar={:.3e} corrupted_velocity_over_bar={:.3e} quadrature_gap_over_certificate={:.3e}",
                    fixture.label, worst[order], corrupted_worst[order], quadrature_gap[order]
                );
            }
            for order in 0..6 {
                assert!(
                    quadrature_gap[order] <= 1.0,
                    "{}: order {order} oracle quadrature has not converged ({:.3e} certificates)",
                    fixture.label,
                    quadrature_gap[order]
                );
                assert!(
                    worst[order] <= 1.0,
                    "{}: order {order} base-moment jet misses the exact θ-derivative by {:.3e} bars",
                    fixture.label,
                    worst[order]
                );
                assert!(
                    order == 0 || corrupted_worst[order] > 1.0,
                    "{}: order {order} bar does not detect a one-ppm edge-velocity corruption ({:.3e} bars)",
                    fixture.label,
                    corrupted_worst[order]
                );
            }
        }
    }

    /// #932 item-2 Phase C: `cell_coeff_jets` must reproduce the hand cell-coeff
    /// total θ-derivatives `c_k(a(θ), θ)` value + gradient (the `eta_u_poly =
    /// dc_da·a_u + coeff_u` / `coeff_bu·db` structure) vs a central FD of the
    /// scalar multivariate Taylor along a smooth `(a, {θ_u})` family. p=3 with the
    /// g-slope at axis 1.
    #[test]
    fn cell_coeff_jets_value_and_grad_932() {
        let p = 3usize;
        let g_axis = 1usize;
        let base_c = [0.2_f64, -0.3, 0.15, 0.05];
        // Minimal but fully-populated fixed pack (per-primary length p).
        let mk_run = |seed: f64| -> Vec<[f64; 4]> {
            (0..p)
                .map(|u| std::array::from_fn(|k| seed * (1.0 + u as f64) * (1.0 + k as f64) * 0.01))
                .collect()
        };
        let fixed = DenestedCellPrimaryFixedPartials {
            dc_da: [1.1, 0.2, 0.03, 0.0],
            dc_daa: [0.07, 0.02, 0.0, 0.0],
            dc_daaa: [0.003, 0.0, 0.0, 0.0],
            coeff_u: mk_run(0.9),
            coeff_au: mk_run(0.4),
            coeff_bu: mk_run(0.5),
            coeff_aau: mk_run(0.12),
            coeff_abu: mk_run(0.16),
            coeff_bbu: mk_run(0.11),
            coeff_aaau: mk_run(0.02),
            coeff_aabu: mk_run(0.03),
            coeff_abbu: mk_run(0.04),
            coeff_bbbu: mk_run(0.05),
        };
        // Smooth family θ: a(θ)=a0+θ·a_u, θ_u(θ)=u0[u]+θ·v[u].
        let a0 = 0.3_f64;
        let a_u = 0.25_f64;
        let v = [0.2_f64, -0.4, 0.33];

        let a_jet = moving(a0, a_u);
        let da = tangent_jet(&a_jet);
        // du[u] = value-0 tangent carrying velocity v[u] in slot 0.
        let du: Vec<Dual2<f64>> = (0..p).map(|u| moving(0.0, v[u])).collect();
        let jets = cell_coeff_jets(base_c, &fixed, g_axis, &ab_monomials(&da, &du[g_axis]), &du);

        // Scalar reference: the TRUE multivariate Taylor `c_k(a(θ), {θ_u(θ)})` with
        // CORRECT factorials on every repeated axis. The non-g axes are linear in
        // `du[u]` (factor 1). The slope axis `g` (= `b`) carries its own pure-`b`
        // powers `½dc_dbb·db²`, `½dc_dabb·da·db²`, `⅙dc_dbbb·db³` (Taylor 1/n!) — NOT
        // the `coeff_bu[g]·db·du[g]` bilinear form, which would double/triple-count
        // the g-diagonal (the gam#932 fix the jet now implements).
        let scalar_c = |theta: f64| -> [f64; 4] {
            let da = a_u * theta;
            let db = v[g_axis] * theta;
            std::array::from_fn(|k| {
                let mut acc = base_c[k]
                    + fixed.dc_da[k] * da
                    + 0.5 * fixed.dc_daa[k] * da * da
                    + fixed.dc_daaa[k] * da * da * da / 6.0;
                // Linear (u != g) axes: bilinear in du[u].
                for u in 0..p {
                    if u == g_axis {
                        continue;
                    }
                    let duu = v[u] * theta;
                    acc += fixed.coeff_u[u][k] * duu
                        + fixed.coeff_au[u][k] * da * duu
                        + 0.5 * fixed.coeff_aau[u][k] * da * da * duu
                        + fixed.coeff_bu[u][k] * db * duu
                        + fixed.coeff_abu[u][k] * da * db * duu
                        + 0.5 * fixed.coeff_bbu[u][k] * db * db * duu
                        + fixed.coeff_aaau[u][k] * da * da * da * duu / 6.0
                        + 0.5 * fixed.coeff_aabu[u][k] * da * da * db * duu
                        + 0.5 * fixed.coeff_abbu[u][k] * da * db * db * duu
                        + fixed.coeff_bbbu[u][k] * db * db * db * duu / 6.0;
                }
                // Slope axis g (= b): pure-b Taylor with 1/n! factorials.
                acc += fixed.coeff_u[g_axis][k] * db
                    + fixed.coeff_au[g_axis][k] * da * db
                    + 0.5 * fixed.coeff_aau[g_axis][k] * da * da * db
                    + 0.5 * fixed.coeff_bu[g_axis][k] * db * db
                    + 0.5 * fixed.coeff_abu[g_axis][k] * da * db * db
                    + fixed.coeff_bbu[g_axis][k] * db * db * db / 6.0;
                acc
            })
        };
        let h = 1e-6_f64;
        let c0 = scalar_c(0.0);
        let cp = scalar_c(h);
        let cm = scalar_c(-h);
        for k in 0..4 {
            assert!(
                (jets[k].value() - c0[k]).abs() <= 1e-12 * (1.0 + c0[k].abs()),
                "c_{k} value {} != {}",
                jets[k].value(),
                c0[k]
            );
            let fd = (cp[k] - cm[k]) / (2.0 * h);
            assert!(
                (jets[k].g - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "c_{k} grad {} != FD {}",
                jets[k].g,
                fd
            );
        }

        // gam#932 g-DIAGONAL Hessian: with each primary in its OWN slot, the cell
        // coefficient jet's `Hess[g,g] = ∂²c/∂b²` MUST equal `coeff_bu[g] = dc_dbb`
        // EXACTLY — NOT `2·dc_dbb`. The pre-fix `coeff_bu[g]·db·du[g]` term gave
        // `dc_dbb·db²` whose second derivative is `2·dc_dbb` (mul's symmetric 2×); the
        // ½-factorial fix restores the true second partial. (`da` here is a pure
        // intercept perturbation with NO primary grad, so it does not leak into the
        // g-slot Hessian — isolating `∂²c/∂b²` cleanly.)
        let da_iso = moving(0.0, 0.0);
        let du_iso: Vec<Dual2<f64>> =
            (0..p).map(|u| moving(0.0, f64::from(u8::from(u == g_axis)))).collect();
        let ab_iso = ab_monomials(&da_iso, &du_iso[g_axis]);
        let jets_iso = cell_coeff_jets(base_c, &fixed, g_axis, &ab_iso, &du_iso);
        for k in 0..4 {
            let hgg = jets_iso[k].h;
            assert!(
                (hgg - fixed.coeff_bu[g_axis][k]).abs()
                    <= 1e-12 * (1.0 + fixed.coeff_bu[g_axis][k].abs()),
                "c_{k} Hess[g,g] {} != dc_dbb {} (2× = the pre-fix g-diagonal bug)",
                hgg,
                fixed.coeff_bu[g_axis][k]
            );
        }
    }

    /// #932 item-2 Phase C: `cell_chi_poly_jets` (the `∂η/∂a = dc_da` family as
    /// jets) value channel == `dc_da[k]`, gradient channel == the hand
    /// `chi_u_poly = dc_daa·a_u + coeff_au` chain, vs a central FD of the scalar
    /// `dc_da_k(a(θ), {θ_u})` Taylor. p=2 with the g-slope at axis 1.
    #[test]
    fn cell_chi_poly_jets_value_and_grad_932() {
        let p = 2usize;
        let g_axis = 1usize;
        let mk_run = |seed: f64| -> Vec<[f64; 4]> {
            (0..p)
                .map(|u| std::array::from_fn(|k| seed * (1.0 + u as f64) * (1.0 + k as f64) * 0.01))
                .collect()
        };
        let fixed = DenestedCellPrimaryFixedPartials {
            dc_da: [1.05, 0.22, 0.04, 0.0],
            dc_daa: [0.08, 0.03, 0.0, 0.0],
            dc_daaa: [0.004, 0.0, 0.0, 0.0],
            coeff_u: mk_run(0.9),
            coeff_au: mk_run(0.4),
            coeff_bu: mk_run(0.5),
            coeff_aau: mk_run(0.12),
            coeff_abu: mk_run(0.16),
            coeff_bbu: mk_run(0.11),
            coeff_aaau: mk_run(0.02),
            coeff_aabu: mk_run(0.03),
            coeff_abbu: mk_run(0.04),
            coeff_bbbu: mk_run(0.05),
        };
        let a_u = 0.25_f64;
        let v = [0.2_f64, -0.4];
        let a_jet = moving(0.3, a_u);
        let da = tangent_jet(&a_jet);
        let du: Vec<Dual2<f64>> = (0..p).map(|u| moving(0.0, v[u])).collect();
        let chi = cell_chi_poly_jets(&fixed, g_axis, &ab_monomials(&da, &du[g_axis]), &du);

        let chi_scalar = |theta: f64| -> [f64; 4] {
            let da = a_u * theta;
            let db = v[g_axis] * theta;
            std::array::from_fn(|k| {
                let mut acc =
                    fixed.dc_da[k] + fixed.dc_daa[k] * da + 0.5 * fixed.dc_daaa[k] * da * da;
                for u in 0..p {
                    let duu = v[u] * theta;
                    acc += fixed.coeff_au[u][k] * duu
                        + fixed.coeff_aau[u][k] * da * duu
                        + fixed.coeff_abu[u][k] * db * duu;
                }
                acc
            })
        };
        let h = 1e-6_f64;
        let c0 = chi_scalar(0.0);
        let cp = chi_scalar(h);
        let cm = chi_scalar(-h);
        for k in 0..4 {
            assert!(
                (chi[k].value() - c0[k]).abs() <= 1e-12 * (1.0 + c0[k].abs()),
                "chi_{k} value {} != {}",
                chi[k].value(),
                c0[k]
            );
            let fd = (cp[k] - cm[k]) / (2.0 * h);
            assert!(
                (chi[k].g - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "chi_{k} grad {} != FD {}",
                chi[k].g,
                fd
            );
        }
    }
    // ── §3c: real-family finite-difference and nested-dual gates ──────────────
    /// A minimal g-only survival marginal-slope family for the §3c directional gates:
    /// scalar score covariance, raw `z`, a 1-col marginal + 1-col slope design, no
    /// score-warp/link-dev/wiggle. Deterministic synthetic data.
    fn make_g_only_flex_family(n: usize) -> SurvivalMarginalSlopeFamily {
        let event: Array1<f64> =
            Array1::from_iter((0..n).map(|i| if (i * 31 + 7) % 5 >= 3 { 1.0 } else { 0.0 }));
        let weights: Array1<f64> =
            Array1::from_iter((0..n).map(|i| 0.5 + ((i * 13 + 4) % 5) as f64 * 0.1));
        let z: Array1<f64> = Array1::from_iter(
            (0..n).map(|i| -1.0 + 2.0 * (((i * 17 + 5) % n) as f64 + 0.5) / (n as f64)),
        );
        let offset_entry: Array1<f64> = Array1::from_iter(
            (0..n).map(|i| -0.4 + 0.7 * (((i * 11 + 3) % n) as f64 + 0.5) / (n as f64)),
        );
        let offset_exit: Array1<f64> = Array1::from_iter(
            (0..n).map(|i| 0.1 + 0.6 * (((i * 19 + 7) % n) as f64 + 0.5) / (n as f64)),
        );
        let derivative_offset_exit: Array1<f64> =
            Array1::from_iter((0..n).map(|i| 0.5 + 0.05 * ((i * 23 + 1) % 3) as f64));
        let marginal_design = Array2::from_shape_fn((n, 1), |(i, _)| {
            0.3 + 0.4 * (((i * 29 + 11) % n) as f64) / (n as f64)
        });
        let slope_design = Array2::from_shape_fn((n, 1), |(i, _)| {
            0.2 + 0.5 * (((i * 37 + 9) % n) as f64) / (n as f64)
        });
        SurvivalMarginalSlopeFamily {
            jeffreys_armed: true,
            latent_law: None,
            n,
            entry_at_origin: Arc::new(Array1::from_elem(n, false)),
            event: Arc::new(event),
            weights: Arc::new(weights),
            z: Arc::new(z.insert_axis(Axis(1))),
            score_covariance: MarginalSlopeCovariance::diagonal(Array1::from(vec![1.0]))
                .unwrap()
                .into(),
            gaussian_frailty_sd: None,
            family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
            derivative_guard: 1e-6,
            design_entry: DesignMatrix::from(Array2::zeros((n, 0))),
            design_exit: DesignMatrix::from(Array2::zeros((n, 0))),
            design_derivative_exit: DesignMatrix::from(Array2::zeros((n, 0))),
            offset_entry: Arc::new(offset_entry),
            offset_exit: Arc::new(offset_exit),
            derivative_offset_exit: Arc::new(derivative_offset_exit),
            marginal_design: DesignMatrix::from(marginal_design),
            slope_layout: DesignMatrix::from(slope_design).into(),
            score_warp: None,
            link_dev: None,
            time_linear_constraints: None,
            time_wiggle_knots: None,
            time_wiggle_degree: None,
            time_wiggle_ncols: 0,
            intercept_warm_starts: None,
            taylor_layout: SharedTaylorLayout::default(),
        }
    }

    /// A score-warp / link-dev deviation runtime for the g+h+w gate.
    fn flex_test_deviation_runtime() -> DeviationRuntime {
        build_score_warp_deviation_block_from_seed(
            &Array1::from(vec![-1.0, 0.0, 1.0]),
            &DeviationBlockConfig {
                degree: 3,
                num_internal_knots: 1,
                penalty_order: 2,
                penalty_orders: vec![1, 2, 3],
                double_penalty: false,
                monotonicity_eps: 1e-4,
            },
        )
        .expect("build test deviation runtime")
        .runtime
    }

    /// A g+h+w survival family: like `make_g_only_flex_family` but with BOTH a
    /// score-warp and a link-dev runtime installed (scalar score dim).
    fn make_ghw_flex_family(n: usize) -> SurvivalMarginalSlopeFamily {
        let mut family = make_g_only_flex_family(n);
        family.score_warp = Some(flex_test_deviation_runtime());
        family.link_dev = Some(flex_test_deviation_runtime());
        family
    }

    /// A partition built for an order-four reader and one built for an order-five one hold, for every
    /// cell and every moment an order-four reader indexes, the same moment within what the cell rule
    /// promises for both and the rounding of both sums. The rule takes more nodes for a higher degree,
    /// so the moments are not bit-identical, and the fixture must reach a cell where they move.
    #[test]
    fn order_four_partition_moments_agree_across_degrees_932() {
        use gam_math::roundoff::accumulation_growth;
        let (four, five) = (moment_degree(4), moment_degree(5));
        let family = make_ghw_flex_family(16);
        let primary = flex_primary_slices(&family);
        let row = 6usize;
        let g = 0.19_f64;
        let h_len = primary.h.as_ref().map_or(0, |range| range.len());
        let w_len = primary.w.as_ref().map_or(0, |range| range.len());
        let beta_h = Array1::from_iter(
            (0..h_len).map(|i| 0.1 + 0.05 * (i as f64) - 0.02 * ((i % 2) as f64)),
        );
        let beta_w = Array1::from_iter(
            (0..w_len).map(|i| -0.08 + 0.04 * (i as f64) + 0.01 * ((i % 3) as f64)),
        );
        let (bh, bw) = (Some(&beta_h), Some(&beta_w));
        let q1 = family.offset_exit[row] + family.marginal_design.to_dense()[[row, 0]] * 0.15;
        let a1 = family
            .solve_row_survival_intercept_with_slot(
                q1,
                g,
                bh,
                bw,
                Some((row, SurvivalInterceptSlotKind::Exit)),
            )
            .expect("intercept solve")
            .0;
        let build = |degree: usize| {
            family
                .build_cached_partition_with_moment_order(row, &primary, a1, g, bh, bw, degree)
                .expect("cached partition")
        };
        let (CachedPartitionCells::Gaussian(derived), CachedPartitionCells::Gaussian(wider)) =
            (build(four), build(five))
        else {
            panic!("a family without a latent law builds the Gaussian cells");
        };
        assert_eq!(derived.len(), wider.len(), "the partition does not depend on the degree");
        let mut moved = 0usize;
        let mut worst_fraction = 0.0_f64;
        for (index, (low, high)) in derived.iter().zip(&wider).enumerate() {
            let (cell_low, cell_high) = (low.partition_cell.cell, high.partition_cell.cell);
            assert!(
                cell_low.left.to_bits() == cell_high.left.to_bits()
                    && cell_low.right.to_bits() == cell_high.right.to_bits(),
                "cell {index} changed its interval with the degree"
            );
            // Each term's relative rounding: its sums and products, and the exponent, which magnifies
            // the rounding of the node and of the cubic. A semi-infinite cell has a closed form, whose
            // moments do not depend on the degree.
            let reach = cell_low.left.abs().max(cell_low.right.abs());
            let [c0, c1, c2, c3] = [cell_low.c0, cell_low.c1, cell_low.c2, cell_low.c3].map(f64::abs);
            let cubic = ((c3 * reach + c2) * reach + c1) * reach + c0;
            let operations = crate::cubic_cell_kernel::TERMINAL_GL_ORDER
                + crate::cubic_cell_kernel::NON_AFFINE_VALUE_TERM_OPERATIONS
                + four;
            let relative = accumulation_growth(operations)
                + accumulation_growth(16) * (reach * reach + (cubic + 1.0) * cubic);
            for k in 0..=four {
                let (at_derived, at_wider) = (low.state.moments[k], high.state.moments[k]);
                if at_derived.to_bits() == at_wider.to_bits() {
                    continue;
                }
                moved += 1;
                assert!(reach.is_finite(), "cell {index}: a closed form moved with the degree");
                let band = relative * reach.powi(k as i32) * (low.state.moments[0] + high.state.moments[0]);
                let gap = (at_derived - at_wider).abs();
                worst_fraction = worst_fraction.max(gap / band);
                assert!(
                    gap <= band,
                    "cell {index} moment M_{k}: {at_derived:e} at degree \
                     {four} vs {at_wider:e} at degree \
                     {five}, gap {gap:e} above the band {band:e}"
                );
            }
        }
        eprintln!(
            "[932 moment degree] {} cells | {moved} moments moved between degree \
             {four} and {five} | worst gap \
             {worst_fraction:.3e} of the band",
            derived.len()
        );
        assert!(
            moved > 0,
            "the fixture must reach a cell whose node count moves with the degree, or the band \
             bounds nothing"
        );
    }

    /// The observed `η`, `χ` and `D` of a timepoint's expansion against values that solve the
    /// intercept anew at every displaced point: the first derivatives without the flexible blocks,
    /// and with both of them the fourth ones along two directions.
    #[test]
    fn flex_timepoint_expansion_matches_differences_of_the_calibrated_values_932() {
        let row = 6usize;
        for (family, order) in [(make_g_only_flex_family(16), 1), (make_ghw_flex_family(16), 4)] {
            let primary = flex_primary_slices(&family);
            let p = primary.total;
            let q1 = family.offset_exit[row] + family.marginal_design.to_dense()[[row, 0]] * 0.15;
            let mut theta = Array1::<f64>::zeros(p);
            theta[primary.q1] = q1;
            theta[primary.qd1] = 1.0;
            theta[primary.g] = 0.2;
            for (range, first, step) in [(&primary.h, 0.1, 0.05), (&primary.w, -0.08, 0.04)] {
                for (i, axis) in range.iter().flat_map(|range| range.clone()).enumerate() {
                    theta[axis] = first + step * i as f64;
                }
            }
            let block = |at: &Array1<f64>, range: &Option<std::ops::Range<usize>>| {
                range.as_ref().map(|range| at.slice(s![range.clone()]).to_owned())
            };
            let z = family.observed_score_projection(row);
            // `[η, χ, D]` at `at`, with the intercept its own coefficients calibrate.
            let values = |at: &Array1<f64>| -> [f64; 3] {
                let (h, w) = (block(at, &primary.h), block(at, &primary.w));
                let (q, slope) = (at[primary.q1], at[primary.g]);
                let (a, _) = family
                    .solve_row_survival_intercept_with_slot(q, slope, h.as_ref(), w.as_ref(), None)
                    .expect("intercept");
                let observed = family
                    .observed_denested_cell_partials(row, a, slope, h.as_ref(), w.as_ref())
                    .expect("observed partials");
                let density = family
                    .evaluate_survival_denom_d(row, a, slope, h.as_ref(), w.as_ref())
                    .expect("density");
                [eval_coeff4_at(&observed.coeff, z), eval_coeff4_at(&observed.dc_da, z), density]
            };
            let layout = SharedTaylorLayout::default().through(4, p).expect("layout");
            let (h, w) = (block(&theta, &primary.h), block(&theta, &primary.w));
            let point = FlexRowPoint {
                q: [0.0, q1, 1.0],
                slope: theta[primary.g],
                beta_h: h.as_ref(),
                beta_w: w.as_ref(),
            };
            let expansion = family
                .flex_timepoint_expansion::<4>(
                    &layout,
                    row,
                    &primary,
                    &point,
                    SurvivalInterceptSlotKind::Exit,
                    true,
                )
                .expect("expansion");
            let jets = [&expansion.eta, &expansion.chi, &expansion.density]
                .map(|jet| FlexRowDerivatives::new(&layout, jet));
            // `Σ_i w_i·[η, χ, D](θ + d_i)`.
            let stencil = |terms: &[(f64, Array1<f64>)]| {
                terms.iter().fold([0.0; 3], |sum, (weight, displacement)| {
                    let at = values(&(&theta + displacement));
                    std::array::from_fn(|k| sum[k] + weight * at[k])
                })
            };
            let unit = |axis: usize, step: f64| {
                let mut out = Array1::<f64>::zeros(p);
                out[axis] = step;
                out
            };
            let close = |label: &str, k: usize, exact: f64, numeric: f64, bound: f64| {
                assert!(
                    (exact - numeric).abs() <= bound * (1.0 + numeric.abs()),
                    "{label} of {}: expansion {exact} differences {numeric}",
                    ["eta", "chi", "D"][k]
                );
            };
            if order == 1 {
                for axis in 0..p {
                    let h = 1e-6;
                    let slope = 0.5 / h;
                    let numeric = stencil(&[(slope, unit(axis, h)), (-slope, unit(axis, -h))]);
                    for k in 0..3 {
                        close(&format!("∂{axis}"), k, jets[k].gradient()[axis], numeric[k], 1e-5);
                    }
                }
                continue;
            }
            let along_u = Array1::from_shape_fn(p, |c| 0.12 + 0.04 * c as f64 - 0.01 * (c % 2) as f64);
            let along_v = Array1::from_shape_fn(p, |c| -0.07 + 0.05 * (c % 3) as f64 + 0.02 * c as f64);
            let exact: [Array2<f64>; 3] = std::array::from_fn(|k| jets[k].fourth(&along_u, &along_v));
            let (hq, ht) = (2.0e-3, 3.0e-3);
            for u in 0..p {
                for v in u..p {
                    // `∂_u ∂_v` as a three-point or a cross stencil, inside the cross stencil of
                    // the two directions.
                    let inner = if u == v {
                        vec![(1.0, hq, 0.0), (-2.0, 0.0, 0.0), (1.0, -hq, 0.0)]
                    } else {
                        vec![(0.25, hq, hq), (-0.25, hq, -hq), (-0.25, -hq, hq), (0.25, -hq, -hq)]
                    };
                    let mut terms = Vec::new();
                    for (sign, t_u, t_v) in
                        [(1.0, ht, ht), (-1.0, ht, -ht), (-1.0, -ht, ht), (1.0, -ht, -ht)]
                    {
                        for (weight, s_u, s_v) in &inner {
                            terms.push((
                                sign * weight / (4.0 * ht * ht * hq * hq),
                                &along_u * t_u + &along_v * t_v + unit(u, *s_u) + unit(v, *s_v),
                            ));
                        }
                    }
                    let numeric = stencil(&terms);
                    for k in 0..3 {
                        close(&format!("[{u}, {v}]"), k, exact[k][[u, v]], numeric[k], 1e-3);
                    }
                }
            }
        }
    }

}
