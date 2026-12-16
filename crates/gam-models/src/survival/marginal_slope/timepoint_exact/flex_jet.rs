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
//! a row's cells gives every derivative in its primaries, and a contraction only reads them. The
//! family directions, whose coefficients move as well, run it on `Dual2<Jet2>` and `Dual2<Jet3>`.
//!
//! The tests check the program against finite differences that solve the moving intercept anew,
//! against `Dual22`, a different nesting, and against the rigid row's own `Tower4` program.

use super::*;
use crate::survival::marginal_slope::timewiggle_geometry::{
    TimewiggleBasisDerivativeRows, TimewiggleQBaseValues, timewiggle_q_from_basis_derivative_rows,
};
use gam_math::nested_dual::{Dual2, JetField};

pub(crate) mod row_expansion;
mod taylor;

pub(crate) use taylor::{FlexRowDerivatives, SharedTaylorLayout};

/// Motion of every family-owned scalar entering one FLEX row along one outer
/// direction.
///
/// The offset entries are deliberately not derivatives of the final
/// `(q0, q1, qd1)` coordinates: when time wiggle is active, the generic q-map
/// owns that nonlinear composition. `probit_scale` is motion of the physical
/// multiplicative probit scale (not log-sigma); a baseline direction sets it to
/// zero, while a learned-scale direction supplies the exact analytic scale
/// derivative stack. This carrier therefore serves baseline, scale, and their
/// combined/polarized directions without another row formula.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FlexFamilyRowDirection {
    pub(crate) entry: f64,
    pub(crate) exit: f64,
    pub(crate) derivative_exit: f64,
    pub(crate) probit_scale: f64,
}

/// One family derivative channel of a complete FLEX row in flattened
/// coefficient coordinates.
#[derive(Clone, Debug)]
pub(crate) struct FlexFamilyCoefficientTerms {
    pub(crate) objective: f64,
    pub(crate) gradient: Array1<f64>,
    pub(crate) hessian: Array2<f64>,
}

/// Exact first and same-direction second family derivatives of a complete FLEX
/// row, plus an optional coefficient-map drift of the first channel.
#[derive(Clone, Debug)]
pub(crate) struct FlexFamilyDirectionRowTerms {
    pub(crate) first: FlexFamilyCoefficientTerms,
    pub(crate) second: FlexFamilyCoefficientTerms,
    pub(crate) directional: Option<FlexFamilyCoefficientTerms>,
}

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

    /// [`Self::combination`] of jets that are affine in the primaries: every one of their
    /// Hessian channels is zero, and so is the sum's, which a carrier need not add up.
    fn affine_combination<'a>(&self, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self
    where
        Self: 'a,
    {
        self.combination(terms)
    }
}

impl FlexJet for f64 {
    const ORDER: usize = 0;

    #[inline]
    fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self {
        factors[0] * self
    }
}

/// Lift any flex scalar through one independent second-order family direction.
///
/// A channel in `v`, `g`, or `h` carries respectively zero, one, or two outer
/// derivatives in addition to its inner homogeneous order. Shifting the Euler
/// factors by that outer order is essential: applying the unshifted factors to
/// all three fields would silently mis-scale calibration's distinguished
/// family derivative. Channels above the row program's certified total order
/// four are truncated explicitly.
impl<J: FlexJet> FlexJet for Dual2<J> {
    const ORDER: usize = if J::ORDER >= 2 { 4 } else { J::ORDER + 2 };

    #[inline]
    fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self {
        let shifted = |outer_order: usize| {
            std::array::from_fn(|inner_order| {
                factors
                    .get(inner_order + outer_order)
                    .copied()
                    .unwrap_or(0.0)
            })
        };
        Self {
            v: self.v.scale_homogeneous_orders(shifted(0)),
            g: self.g.scale_homogeneous_orders(shifted(1)),
            h: self.h.scale_homogeneous_orders(shifted(2)),
        }
    }

    fn affine_combination<'a>(&self, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self
    where
        Self: 'a,
    {
        Self {
            v: self.v.affine_combination(terms.clone().map(|(weight, x)| (weight, &x.v))),
            g: self.g.affine_combination(terms.clone().map(|(weight, x)| (weight, &x.g))),
            h: self.h.affine_combination(terms.map(|(weight, x)| (weight, &x.h))),
        }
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

/// Value, gradient and Hessian in the primaries.
#[derive(Clone)]
struct Jet2 {
    v: f64,
    g: Vec<f64>,
    h: Vec<f64>,
}

impl Jet2 {
    /// A jet from explicit channels: `g` length `p`, `h` length `p*p` (or empty
    /// for the grad-only path, treated as the zero Hessian).
    fn from_parts(v: f64, g: &[f64], h: &[f64]) -> Self {
        let p = g.len();
        let hv = if h.is_empty() {
            vec![0.0; p * p]
        } else {
            assert_eq!(h.len(), p * p, "Jet2::from_parts Hessian length");
            h.to_vec()
        };
        Jet2 {
            v,
            g: g.to_vec(),
            h: hv,
        }
    }

    #[inline]
    fn p(&self) -> usize {
        self.g.len()
    }

    #[inline]
    fn scale_homogeneous_from(&self, offset: usize, factors: [f64; 6]) -> Self {
        assert!(offset + 2 < factors.len());
        Jet2 {
            v: factors[offset] * self.v,
            g: self
                .g
                .iter()
                .map(|&channel| factors[offset + 1] * channel)
                .collect(),
            h: self
                .h
                .iter()
                .map(|&channel| factors[offset + 2] * channel)
                .collect(),
        }
    }
}

impl JetField for Jet2 {
    #[inline]
    fn value(&self) -> f64 {
        self.v
    }
    fn add(&self, o: &Self) -> Self {
        let p = self.p();
        let mut g = vec![0.0; p];
        let mut h = vec![0.0; p * p];
        for i in 0..p {
            g[i] = self.g[i] + o.g[i];
        }
        for k in 0..p * p {
            h[k] = self.h[k] + o.h[k];
        }
        Jet2 {
            v: self.v + o.v,
            g,
            h,
        }
    }
    fn sub(&self, o: &Self) -> Self {
        let p = self.p();
        let mut g = vec![0.0; p];
        let mut h = vec![0.0; p * p];
        for i in 0..p {
            g[i] = self.g[i] - o.g[i];
        }
        for k in 0..p * p {
            h[k] = self.h[k] - o.h[k];
        }
        Jet2 {
            v: self.v - o.v,
            g,
            h,
        }
    }
    fn mul(&self, o: &Self) -> Self {
        let p = self.p();
        let mut g = vec![0.0; p];
        let mut h = vec![0.0; p * p];
        for i in 0..p {
            g[i] = self.v * o.g[i] + self.g[i] * o.v;
        }
        for i in 0..p {
            for j in 0..p {
                h[i * p + j] = self.v * o.h[i * p + j]
                    + self.g[i] * o.g[j]
                    + self.g[j] * o.g[i]
                    + self.h[i * p + j] * o.v;
            }
        }
        Jet2 {
            v: self.v * o.v,
            g,
            h,
        }
    }
    fn scale(&self, s: f64) -> Self {
        Jet2 {
            v: self.v * s,
            g: self.g.iter().map(|&x| x * s).collect(),
            h: self.h.iter().map(|&x| x * s).collect(),
        }
    }
    #[inline]
    fn neg(&self) -> Self {
        self.scale(-1.0)
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        // Order-≤2 reads only [f, f', f''].
        let p = self.p();
        let (f, f1, f2) = (d[0], d[1], d[2]);
        let mut g = vec![0.0; p];
        let mut h = vec![0.0; p * p];
        for i in 0..p {
            g[i] = f1 * self.g[i];
        }
        for i in 0..p {
            for j in 0..p {
                h[i * p + j] = f2 * self.g[i] * self.g[j] + f1 * self.h[i * p + j];
            }
        }
        Jet2 { v: f, g, h }
    }
    fn constant_like(&self, v: f64) -> Self {
        // The default routes through `compose_unary([v, 0, 0, 0, 0])`, which
        // allocates the p*p Hessian and then fills every entry with
        // `0*g[i]*g[j] + 0*h[i][j]`. Allocate the zeros once and skip the
        // arithmetic. (#932)
        let p = self.p();
        Jet2 {
            v,
            g: vec![0.0; p],
            h: vec![0.0; p * p],
        }
    }
    fn with_value(&self, v: f64) -> Self {
        Jet2 {
            v,
            g: self.g.clone(),
            h: self.h.clone(),
        }
    }
}

impl FlexJet for Jet2 {
    const ORDER: usize = 2;

    #[inline]
    fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self {
        self.scale_homogeneous_from(0, factors)
    }

    fn combination<'a>(&self, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self {
        let mut sum = self.affine_combination(terms.clone());
        for (weight, x) in terms {
            sum.h.iter_mut().zip(&x.h).for_each(|(h, xh)| *h += weight * xh);
        }
        sum
    }

    fn affine_combination<'a>(&self, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self {
        let mut sum = self.constant_like(0.0);
        for (weight, x) in terms {
            sum.v += weight * x.v;
            sum.g.iter_mut().zip(&x.g).for_each(|(g, xg)| *g += weight * xg);
        }
        sum
    }
}

/// An [`Jet2`] base plus one nilpotent ε (`ε² = 0`) holding another [`Jet2`].
/// After seeding the timepoint jets' ε-parts with their directional derivatives,
/// the ε-Hessian of the evaluated NLL is `Σ_c ℓ_{abc} dir_c = (D_dir H)[a][b]`.
#[derive(Clone)]
struct Jet3 {
    base: Jet2,
    eps: Jet2,
}

impl JetField for Jet3 {
    #[inline]
    fn value(&self) -> f64 {
        self.base.v
    }
    fn add(&self, o: &Self) -> Self {
        Jet3 {
            base: self.base.add(&o.base),
            eps: self.eps.add(&o.eps),
        }
    }
    fn sub(&self, o: &Self) -> Self {
        Jet3 {
            base: self.base.sub(&o.base),
            eps: self.eps.sub(&o.eps),
        }
    }
    fn mul(&self, o: &Self) -> Self {
        Jet3 {
            base: self.base.mul(&o.base),
            eps: self.base.mul(&o.eps).add(&self.eps.mul(&o.base)),
        }
    }
    fn scale(&self, s: f64) -> Self {
        Jet3 {
            base: self.base.scale(s),
            eps: self.eps.scale(s),
        }
    }
    #[inline]
    fn neg(&self) -> Self {
        self.scale(-1.0)
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        let base = self.base.compose_unary([d[0], d[1], d[2], d[3], d[4]]);
        // f'(base) as a Jet2 (consumes [f', f'', f''']).
        let fprime = self.base.compose_unary([d[1], d[2], d[3], d[4], d[4]]);
        let eps = fprime.mul(&self.eps);
        Jet3 { base, eps }
    }
    fn constant_like(&self, v: f64) -> Self {
        // The default also builds the all-zero `fprime` and runs a full
        // `Jet2::mul` against it; both products are structurally zero. (#932)
        Jet3 {
            base: self.base.constant_like(v),
            eps: self.eps.constant_like(0.0),
        }
    }
    fn with_value(&self, v: f64) -> Self {
        // The real value channel lives in the base part.
        Jet3 {
            base: self.base.with_value(v),
            eps: self.eps.clone(),
        }
    }
}

impl FlexJet for Jet3 {
    const ORDER: usize = 3;

    #[inline]
    fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self {
        Jet3 {
            base: self.base.scale_homogeneous_from(0, factors),
            eps: self.eps.scale_homogeneous_from(1, factors),
        }
    }

    fn affine_combination<'a>(&self, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self {
        Jet3 {
            base: self.base.affine_combination(terms.clone().map(|(weight, x)| (weight, &x.base))),
            eps: self.eps.affine_combination(terms.clone().map(|(weight, x)| (weight, &x.eps))),
        }
    }
}

/// Inner coefficient algebra used by the baseline-family row evaluator.
///
/// `Jet2` owns the coefficient value/score/Hessian channels. `Jet3` adds one
/// nilpotent coefficient direction whose epsilon part is the exact directional
/// drift of those same channels. The outer family coordinate is supplied by
/// `Dual2<J>` and is intentionally absent from this constructor.
trait FlexCoefficientJet: FlexJet {
    fn affine(
        value: f64,
        gradient: Vec<f64>,
        directional_value: f64,
        directional_gradient: Vec<f64>,
    ) -> Self;

    fn constant(value: f64, dimension: usize) -> Self {
        Self::affine(value, vec![0.0; dimension], 0.0, vec![0.0; dimension])
    }

    fn owned_base_terms(&self) -> FlexFamilyCoefficientTerms;

    fn owned_directional_terms(&self) -> Option<FlexFamilyCoefficientTerms>;
}

fn owned_jet2_terms(jet: &Jet2) -> FlexFamilyCoefficientTerms {
    let dimension = jet.g.len();
    FlexFamilyCoefficientTerms {
        objective: jet.v,
        gradient: Array1::from_vec(jet.g.clone()),
        hessian: Array2::from_shape_vec((dimension, dimension), jet.h.clone())
            .expect("Jet2 coefficient Hessian shape invariant"),
    }
}

impl FlexCoefficientJet for Jet2 {
    fn affine(
        value: f64,
        gradient: Vec<f64>,
        directional_value: f64,
        directional_gradient: Vec<f64>,
    ) -> Self {
        assert!(
            directional_value == 0.0 && directional_gradient.iter().all(|value| *value == 0.0),
            "Jet2 cannot erase a coefficient-direction seed; use Jet3"
        );
        Self::from_parts(value, &gradient, &[])
    }

    fn owned_base_terms(&self) -> FlexFamilyCoefficientTerms {
        owned_jet2_terms(self)
    }

    fn owned_directional_terms(&self) -> Option<FlexFamilyCoefficientTerms> {
        None
    }
}

impl FlexCoefficientJet for Jet3 {
    fn affine(
        value: f64,
        gradient: Vec<f64>,
        directional_value: f64,
        directional_gradient: Vec<f64>,
    ) -> Self {
        Self {
            base: Jet2::from_parts(value, &gradient, &[]),
            eps: Jet2::from_parts(directional_value, &directional_gradient, &[]),
        }
    }

    fn owned_base_terms(&self) -> FlexFamilyCoefficientTerms {
        owned_jet2_terms(&self.base)
    }

    fn owned_directional_terms(&self) -> Option<FlexFamilyCoefficientTerms> {
        Some(owned_jet2_terms(&self.eps))
    }
}

/// The highest numeric cell moment an order-`order` jet reads: `M_0..M_4`, each raised by the
/// `z`-degree `6·order` of the integrand's own motion.
pub(crate) const fn moment_degree(order: usize) -> usize {
    4 + 6 * order
}

/// The order of the partitions the family directions read.
pub(crate) const FAMILY_DIRECTION_ORDER: usize = <Dual2<Jet3> as FlexJet>::ORDER;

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

/// The calibration residual term `C·M` as a **distinguished-derivative
/// projector**, NOT an ordinary product. (`C = self` the coefficient jet,
/// `M = m` the moment jet.)
///
/// ## Why a projector and not `mul`
///
/// The calibration residual is `R = ∫ η e^{−q} dz = Σ_k C_k M_k`, and its
/// derivatives must equal the calibration constraint tensors `∂_θ R = ∫ η_θ
/// e^{−q}` whose FIRST (lead) index is forced onto the coefficient η. The
/// moment carries the `e^{−q}` motion (`M_a = −∫ z^k η η_a e^{−q}`), so when
/// both `C` and `M` move with the same θ, an ordinary jet product
/// `tangent(C)·M` double-counts the shared η-motion: at order n it gives
/// every `(j,m)` split the binomial weight, which is too large by `(j+m)/j`.
///
/// ## The exact law (distinguished-derivative averaging)
///
/// Average over which of the `r = |I|` derivative slots is the distinguished
/// (lead) one; a term `C_A M_B` (A on the coefficient, B on the moment)
/// survives iff the lead slot lies in A, which happens with probability
/// `|A|/|I|`:
///
/// ```text
///   P_I(C,M) = Σ_{A⊔B=I, A≠∅}  (|A| / |I|)  C_A M_B ,   weight j/(j+m), j=|A|.
/// ```
///
/// Orders 1–4:
///
/// ```text
///   P_i    = C_i M
///   P_ij   = C_ij M + ½(C_i M_j + C_j M_i)
///   P_ijk  = C_ijk M + ⅔ Σ C_ij M_k + ⅓ Σ C_i M_jk
///   P_ijkl = C_ijkl M + ¾ Σ C_ijk M_l + ½ Σ C_ij M_kl + ¼ Σ C_i M_jkl
/// ```
///
/// Along a scalar path the law collapses to the closed form
/// `P_n = Σ_j C(n,j)·(j/n)·C^(j)M^(n−j) = Σ_j C(n−1,j−1) C^(j)M^(n−j)
///      = d^(n−1)/dt^(n−1) (C′M)` — i.e. `½/⅔,⅓/¾,½,¼` are not empirical
/// fudge factors but `binom(n−1,j−1)/binom(n,j)`. The implementation below
/// generates them for every channel as `E⁻¹((E C)M)`; no order-specific table
/// remains. It is verified channel-for-channel against the true `R_ij…`
/// integrals (gam#932).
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

/// The observed index `η`, its slope `χ` and the density normalization `D` of one timepoint on any
/// carrier, with the intercept lifted over the cells once per order.
///
/// The caller seeds the slope `b_jet`, the primaries' motions `du`, the marginal index `q_jet` with
/// its coefficient and family motions, and `scale_ratio_jet`, the probit scale over the one already
/// in the cached coefficients.
fn flex_timepoint_inputs_generic<J: FlexJet + MomentTerm>(
    template: &J,
    b_jet: &J,
    du: &[J],
    a0: f64,
    d_check: f64,
    primary_g: usize,
    infl: Option<usize>,
    q_jet: &J,
    scale_ratio_jet: &J,
    z_obs: f64,
    o_infl: f64,
    obs_coeff: [f64; 4],
    obs_fixed: &DenestedCellPrimaryFixedPartials,
    calibration: &CalibrationJetInputs<'_>,
) -> Result<(J, J, J), String> {
    let residual = |a: &J| {
        calibration_residual_jet(a, b_jet, primary_g, du, q_jet, scale_ratio_jet, calibration)
    };
    let a_jet = lift_intercept_flex(template, a0, 1.0 / d_check, J::ORDER, residual);

    // Observed eta/chi: the OBSERVED cell coefficient `c_k(a, {θ_u})` and its
    // `∂_a` (= χ) built as MULTIVARIATE jets over ALL primaries (g/h/w) via
    // `cell_coeff_jets`/`cell_chi_poly_jets` on the OBSERVED-point fixed pack
    // `obs_fixed` (the analogue of the calibration cells' pack: `coeff_u[g]=dc_db`,
    // `coeff_u[h]=b·H(z_obs)`, `coeff_u[w]=link_basis(a,b)`, with their a/b
    // partials). Composing with the lifted `a_jet` + the directional `du` seeds
    // carries the h/w cross-derivatives to ALL orders automatically — replacing
    // the (a,b)-only `observed_coeff_component_jet` + frozen-scalar channels.
    // `eta = Σ_k c_k·z_obs^k + o_infl (+ the infl primary's unit partial)`.
    let ab = ab_monomials(&tangent_jet(&a_jet), &du[primary_g]);
    let eta_coeff_base = cell_coeff_jets(obs_coeff, obs_fixed, primary_g, &ab, du);
    let chi_coeff_base = cell_chi_poly_jets(obs_fixed, primary_g, &ab, du);
    let eta_coeff =
        std::array::from_fn(|coefficient| eta_coeff_base[coefficient].mul(scale_ratio_jet));
    let chi_coeff =
        std::array::from_fn(|coefficient| chi_coeff_base[coefficient].mul(scale_ratio_jet));
    let mut eta = add_const(&eval_coeff_jet_at(&eta_coeff, z_obs), o_infl);
    if let Some(infl_axis) = infl {
        // ∂η₁/∂o_infl = 1: the absorbed-influence offset shifts η₁ additively
        // (#461), independent of the calibration cells, so its only partial is
        // the unit slope on its own primary.
        eta = eta.add(&du[infl_axis]);
    }
    let chi = eval_coeff_jet_at(&chi_coeff, z_obs);

    // D normalization = |F_a|. On the Gaussian law it is Σ_cells INV_TWO_PI·Σ_k
    // χ_k·M_k, with the cell coeff / chi-poly jets through the lifted `a_jet` (the
    // `da` tangent above) and the moving-edge jets through `(a_jet, b_jet)`. On a
    // declared finite law it is `Σ_k w_k χ_k φ(η_k)` over the law's nodes (gam#2948).
    let mut d = const_jet_like(template, 0.0);
    match calibration {
        CalibrationJetInputs::Cells(cells) => {
            for cell in cells {
                let c_pos_base =
                    cell_coeff_jets(cell.base_pos_coeffs, cell.fixed, primary_g, &ab, du);
                let chi_jets_base = cell_chi_poly_jets(cell.fixed, primary_g, &ab, du);
                let c_pos = std::array::from_fn(|coefficient| {
                    c_pos_base[coefficient].mul(scale_ratio_jet)
                });
                let chi_jets = std::array::from_fn(|coefficient| {
                    chi_jets_base[coefficient].mul(scale_ratio_jet)
                });
                let edge_l = cell_edge_jet(&a_jet, b_jet, cell.left_edge, cell.cell_left);
                let edge_r = cell_edge_jet(&a_jet, b_jet, cell.right_edge, cell.cell_right);
                d = d.add(&flex_timepoint_d_cell(
                    template,
                    &c_pos,
                    &chi_jets,
                    edge_l.as_ref(),
                    edge_r.as_ref(),
                    cell.numeric_moments,
                ));
            }
        }
        CalibrationJetInputs::Law { nodes, scale } => {
            for node in nodes.iter() {
                let argument = law_node_argument_jet(&a_jet, b_jet, node);
                let eta_node =
                    law_node_eta_jet(&argument, b_jet, du, node, *scale, scale_ratio_jet);
                let chi_node = law_node_chi_jet(&argument, du, node, *scale, scale_ratio_jet);
                let density = eta_node.compose_unary_order5(normal_pdf_stack(eta_node.value()));
                d = d.add(&chi_node.mul(&density).scale(node.weight));
            }
        }
    }

    Ok((eta, chi, d))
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

/// The intercept `a(θ)` of the calibration `R(a(θ), θ) = 0` as a jet, from its value `a0`.
///
/// Each pass is `A ← A − R(A)·inv_fa` with the inverse slope `1/F_a` at the origin. The error `e_r`
/// after `r` passes satisfies `e_{r+1} = (1 − inv_fa·F_a)·e_r + O(e_r²)`, where the bracket has no
/// value, so each pass settles one more derivative order and an order-`p` jet needs exactly `p`.
fn lift_intercept_flex<J: FlexJet>(
    template: &J,
    a0: f64,
    inv_fa: f64,
    iters: usize,
    residual: impl Fn(&J) -> J,
) -> J {
    let mut a = const_jet_like(template, a0);
    for _ in 0..iters {
        let r = residual(&a);
        a = a.sub(&r.scale(inv_fa));
    }
    a
}

/// The per-row calibration residual jet `R(A)` for [`lift_intercept_flex`],
/// summed over a timepoint's cells: `Σ_cells INV_TWO_PI·Σ_k tangent(c_posₖ(A))·
/// Mₖ(A)` plus the q-marginal self-term carried by the complete generic `q_jet`
/// and the complete generic probit `scale_ratio_jet` (the
/// historical `f_u[q] += φ(q)` boundary term of the calibration). The cells are
/// supplied as `(base_pos_coeffs, fixed, edges, finiteness, numeric_moments)` so
/// the coefficient jets and moment jets are rebuilt at the current iterate `A`.
/// On a declared finite law the cell integral is the node sum
/// `Σ_k w_k tangent(Φ(η_k(A)))` (gam#2948).
fn calibration_residual_jet<J: FlexJet + MomentTerm>(
    a_jet: &J,
    b_jet: &J,
    g_axis: usize,
    du: &[J],
    q_jet: &J,
    scale_ratio_jet: &J,
    calibration: &CalibrationJetInputs<'_>,
) -> J {
    let mut r = const_jet_like(a_jet, 0.0);
    match calibration {
        CalibrationJetInputs::Cells(cells) => {
            let ab = ab_monomials(&tangent_jet(a_jet), &du[g_axis]);
            let inv_two_pi = std::f64::consts::TAU.recip();
            for cell in cells {
                // Positive cell coefficients as jets in (A, primaries).
                let c_pos_base =
                    cell_coeff_jets(cell.base_pos_coeffs, cell.fixed, g_axis, &ab, du);
                let c_pos = std::array::from_fn(|coefficient| {
                    c_pos_base[coefficient].mul(scale_ratio_jet)
                });
                // Moving edge jets: Crossing edges move with A/b, Fixed edges are static.
                let edge_l = cell_edge_jet(a_jet, b_jet, cell.left_edge, cell.cell_left);
                let edge_r = cell_edge_jet(a_jet, b_jet, cell.right_edge, cell.cell_right);
                let m = base_moment_jets(
                    &c_pos,
                    edge_l.as_ref(),
                    edge_r.as_ref(),
                    cell.numeric_moments,
                );
                // Σ_k moment_term(c_posₖ, Mₖ): the EXACT de-nested calibration residual
                // `∫ η_θ e^{−q}`. `moment_term` strips c's value (F's VALUE is carried by
                // the scalar seed) AND applies the `j/(j+m)` Leibniz weights so the lead
                // derivative always lands on the coefficient polynomial η — a plain
                // `tangent(c)·M` over-counts every split-derivative term by its binomial
                // weight, doubling the lifted intercept Hessian `a_uv` (gam#932 base gates).
                let mut cell_r = const_jet_like(a_jet, 0.0);
                for k in 0..4 {
                    cell_r = cell_r.add(&c_pos[k].moment_term(&m[k]));
                }
                r = r.add(&cell_r.scale(inv_two_pi));
            }
        }
        // On a finite law the calibration is the node sum itself, so composing `Φ`
        // through each node's index jet carries its exact θ-derivatives with no
        // distinguished-derivative projector. The value channel is dropped exactly
        // as the cells' projector drops it: the scalar seed carries it.
        CalibrationJetInputs::Law { nodes, scale } => {
            for node in nodes.iter() {
                let argument = law_node_argument_jet(a_jet, b_jet, node);
                let eta_node =
                    law_node_eta_jet(&argument, b_jet, du, node, *scale, scale_ratio_jet);
                r = r.add(
                    &eta_node
                        .compose_unary_order5(normal_cdf_tangent_stack(eta_node.value()))
                        .scale(node.weight),
                );
            }
        }
    }
    // The marginal's side `Φ(−q)`, without its value as in the cells' projector.
    let q_self = q_jet.compose_unary_order5(normal_cdf_tangent_stack(q_jet.value())).neg();
    r.add(&q_self)
}

/// Per-cell inputs for [`calibration_residual_jet`]: the positive base
/// coefficients, the fixed-partial pack, the cell edges (location + provenance),
/// and the numeric moment vector. Borrowed from the cached partition.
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
/// lifted intercept and the slope.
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
    scale_ratio_jet: &J,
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
    eta.scale(scale).mul(scale_ratio_jet)
}

/// `χ_k = ∂η_k/∂a = s·(1 + w′(U))` at one node of a declared finite law, as a jet.
fn law_node_chi_jet<J: FlexJet>(
    argument: &J,
    du: &[J],
    node: &CachedLawNode,
    scale: f64,
    scale_ratio_jet: &J,
) -> J {
    let [_, w1, w2, w3] = node.link_stack;
    let mut chi = add_const(
        &argument.compose_unary_order5([w1, w2, w3, 0.0, 0.0, 0.0]),
        1.0,
    );
    for &(axis, [_, c1, c2, c3]) in &node.link_basis {
        chi = chi.add(&du[axis].mul(&argument.compose_unary_order5([c1, c2, c3, 0.0, 0.0, 0.0])));
    }
    chi.scale(scale).mul(scale_ratio_jet)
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
            .affine_combination(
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

/// #932 item-2 Phase C: the per-row density normalization `D = Σ_cells ∫ G0 dz`
/// (`G0 = χ·w`, `w = e^{−q}/2π`) as a jet at any `FlexJet` order, carrying its
/// exact θ-derivatives (the hand D-path `d_u`/`d_uv` are this jet's grad/Hess).
///
/// Per cell `D_cell = INV_TWO_PI · Σ_k χ_k · M_k`, where `χ_k` are the cell's
/// `dc_da` polynomial coefficients as jets ([`cell_chi_poly_jets`]) and `M_k` are
/// the cell's normalization moments as jets ([`base_moment_jets`], carrying both
/// the coefficient motion and the moving-edge sliver). The single-source magic:
/// the hand path forms `d_u` by EXPLICITLY assembling `χ_u − χ·η·η_u` + boundary
/// flux; the jet product `χ_k·M_k` reproduces all three terms automatically —
/// `χ_u` from `χ_k`'s motion, `−χ·η·η_u` from `M_k`'s interior `e^{−Δq}` factor
/// (`∂M_k = −Σ_m(η∂η)_m M_{k+m}`), and the boundary flux from `M_k`'s edge
/// sliver. `c_jets` are the cell's `c0..c3` jets ([`cell_coeff_jets`]) feeding the
/// moment exponent; `edge_l`/`edge_r` the moving edge jets; `moments` the cell's
/// NUMERIC moment vector (≥ `4 + 6` entries for the `e^{−Δq}` expansion).
fn flex_timepoint_d_cell<J: FlexJet>(
    template: &J,
    c_jets: &[J; 4],
    chi_jets: &[J; 4],
    edge_l: Option<&J>,
    edge_r: Option<&J>,
    numeric_moments: &[f64],
) -> J {
    let m = base_moment_jets(c_jets, edge_l, edge_r, numeric_moments);
    let mut acc = const_jet_like(template, 0.0);
    for (k, chi_k) in chi_jets.iter().enumerate() {
        acc = acc.add(&chi_k.mul(&m[k]));
    }
    acc.scale(std::f64::consts::TAU.recip())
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

/// Build the `flex_timepoint_inputs_generic` calibration inputs for a timepoint
/// from a cached partition — the `cached → jet-inputs` bridge. Borrows the cached
/// cells, or the cached nodes of a declared finite law (gam#2948).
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

struct FlexFamilyCoefficientJets<J: FlexCoefficientJet> {
    template: Dual2<J>,
    q0: Dual2<J>,
    q1: Dual2<J>,
    qd1: Dual2<J>,
    g: Dual2<J>,
    scale_ratio: Dual2<J>,
    du: Vec<Dual2<J>>,
    o_infl: f64,
}

enum FlexCoefficientRowDirection<'a> {
    /// Move the canonical flattened coefficient vector while holding every
    /// coefficient-to-row map fixed.
    Beta(&'a Array1<f64>),
    /// Move one coefficient-to-row design map.  The epsilon seed owns both
    /// `X_psi beta` and `X_psi`, so the resulting Jet3 channel includes the
    /// derivative of the score/Hessian pullback, not only row-value motion.
    Design {
        block: usize,
        derivative_row: &'a Array1<f64>,
        beta: &'a Array1<f64>,
        coefficient_range: std::ops::Range<usize>,
    },
}

fn add_coefficient_row(
    gradient: &mut [f64],
    range: &std::ops::Range<usize>,
    row: ndarray::ArrayView1<'_, f64>,
    channel: &str,
) -> Result<(), String> {
    if range.len() != row.len() {
        return Err(format!(
            "survival marginal-slope FLEX family {channel} coefficient row width {} != flattened range width {}",
            row.len(),
            range.len(),
        ));
    }
    for (axis, value) in range.clone().zip(row.iter().copied()) {
        gradient[axis] += value;
    }
    Ok(())
}

fn coefficient_affine<J: FlexCoefficientJet>(
    value: f64,
    gradient: Vec<f64>,
    coefficient_direction: Option<&FlexCoefficientRowDirection<'_>>,
    design_affected: bool,
) -> J {
    let dimension = gradient.len();
    let mut directional_gradient = vec![0.0; dimension];
    let directional_value = match coefficient_direction {
        None => 0.0,
        Some(FlexCoefficientRowDirection::Beta(direction)) => gradient
            .iter()
            .zip(direction.iter())
            .map(|(&coefficient, &step)| coefficient * step)
            .sum(),
        Some(FlexCoefficientRowDirection::Design {
            derivative_row,
            beta,
            coefficient_range,
            ..
        }) if design_affected => {
            for (axis, value) in coefficient_range
                .clone()
                .zip(derivative_row.iter().copied())
            {
                directional_gradient[axis] = value;
            }
            derivative_row.dot(*beta)
        }
        Some(FlexCoefficientRowDirection::Design { .. }) => 0.0,
    };
    J::affine(value, gradient, directional_value, directional_gradient)
}

fn lifted_coefficient_affine<J: FlexCoefficientJet>(
    value: f64,
    gradient: Vec<f64>,
    coefficient_direction: Option<&FlexCoefficientRowDirection<'_>>,
    design_affected: bool,
    family_first: f64,
    family_second: f64,
) -> Dual2<J> {
    let dimension = gradient.len();
    Dual2 {
        v: coefficient_affine(value, gradient, coefficient_direction, design_affected),
        g: J::constant(family_first, dimension),
        h: J::constant(family_second, dimension),
    }
}

fn one_hot_coefficient_gradient(dimension: usize, axis: usize) -> Vec<f64> {
    let mut gradient = vec![0.0; dimension];
    gradient[axis] = 1.0;
    gradient
}

impl SurvivalMarginalSlopeFamily {
    fn validate_flex_family_coefficient_state(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        slices: &BlockSlices,
        first: FlexFamilyRowDirection,
        second: FlexFamilyRowDirection,
        coefficient_direction: Option<&FlexCoefficientRowDirection<'_>>,
    ) -> Result<(), String> {
        if row >= self.n {
            return Err(format!(
                "survival marginal-slope FLEX family row {row} is out of range for n={}",
                self.n
            ));
        }
        let directions = [
            first.entry,
            first.exit,
            first.derivative_exit,
            first.probit_scale,
            second.entry,
            second.exit,
            second.derivative_exit,
            second.probit_scale,
        ];
        if directions.iter().any(|value| !value.is_finite()) {
            return Err(
                "survival marginal-slope FLEX family row directions must be finite".to_string(),
            );
        }
        match coefficient_direction {
            Some(FlexCoefficientRowDirection::Beta(direction)) => {
                if direction.len() != slices.total {
                    return Err(format!(
                        "survival marginal-slope FLEX family beta direction length {} != flattened coefficient width {}",
                        direction.len(),
                        slices.total,
                    ));
                }
                if direction.iter().any(|value| !value.is_finite()) {
                    return Err(
                        "survival marginal-slope FLEX family beta direction must be finite"
                            .to_string(),
                    );
                }
            }
            Some(FlexCoefficientRowDirection::Design {
                block,
                derivative_row,
                beta,
                coefficient_range,
            }) => {
                if !matches!(*block, 1 | 2) {
                    return Err(format!(
                        "survival marginal-slope FLEX family design direction supports marginal/slope blocks 1 or 2, got block {block}"
                    ));
                }
                let expected_range = if *block == 1 {
                    &slices.marginal
                } else {
                    &slices.slope
                };
                if coefficient_range != expected_range {
                    return Err(format!(
                        "survival marginal-slope FLEX family design direction block {block} range {:?} != canonical {:?}",
                        coefficient_range, expected_range,
                    ));
                }
                if derivative_row.len() != coefficient_range.len()
                    || beta.len() != coefficient_range.len()
                {
                    return Err(format!(
                        "survival marginal-slope FLEX family design direction block {block} widths disagree: derivative={}, beta={}, range={}",
                        derivative_row.len(),
                        beta.len(),
                        coefficient_range.len(),
                    ));
                }
                if coefficient_range.end > slices.total {
                    return Err(format!(
                        "survival marginal-slope FLEX family design direction range {:?} exceeds flattened width {}",
                        coefficient_range, slices.total,
                    ));
                }
                if derivative_row.iter().any(|value| !value.is_finite()) {
                    return Err(
                        "survival marginal-slope FLEX family design derivative row must be finite"
                            .to_string(),
                    );
                }
            }
            None => {}
        }

        let mut expected = vec![
            ("time", slices.time.clone()),
            ("marginal", slices.marginal.clone()),
            ("slope", slices.slope.clone()),
        ];
        if let Some(range) = slices.score_warp.as_ref() {
            expected.push(("score warp", range.clone()));
        }
        if let Some(range) = slices.link_dev.as_ref() {
            expected.push(("link deviation", range.clone()));
        }
        if let Some(range) = slices.influence.as_ref() {
            expected.push(("influence", range.clone()));
        }
        if block_states.len() != expected.len() {
            return Err(format!(
                "survival marginal-slope FLEX family coefficient map expects {} block states, got {}",
                expected.len(),
                block_states.len(),
            ));
        }
        for (block_index, (block_state, (name, range))) in
            block_states.iter().zip(expected.iter()).enumerate()
        {
            if block_state.beta.len() != range.len() {
                return Err(format!(
                    "survival marginal-slope FLEX family {name} block {block_index} beta width {} != layout width {}",
                    block_state.beta.len(),
                    range.len(),
                ));
            }
        }
        for (block, name) in [(0usize, "time"), (1, "marginal"), (2, "slope")] {
            if block_states[block].eta.len() <= row {
                return Err(format!(
                    "survival marginal-slope FLEX family {name} block eta length {} does not contain row {row}",
                    block_states[block].eta.len(),
                ));
            }
        }
        Ok(())
    }

    fn build_flex_family_coefficient_jets<J: FlexCoefficientJet>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        primary: &FlexPrimarySlices,
        slices: &BlockSlices,
        first: FlexFamilyRowDirection,
        second: FlexFamilyRowDirection,
        coefficient_direction: Option<&FlexCoefficientRowDirection<'_>>,
    ) -> Result<FlexFamilyCoefficientJets<J>, String> {
        let dimension = slices.total;
        let design_targets_marginal = matches!(
            coefficient_direction,
            Some(FlexCoefficientRowDirection::Design { block: 1, .. })
        );
        let design_targets_slope = matches!(
            coefficient_direction,
            Some(FlexCoefficientRowDirection::Design { block: 2, .. })
        );
        let q_values = self.row_dynamic_q_values(row, block_states)?;
        let time_entry_chunk = self
            .design_entry
            .try_row_chunk(row..row + 1)
            .map_err(|error| format!("FLEX family design_entry row: {error}"))?;
        let time_exit_chunk = self
            .design_exit
            .try_row_chunk(row..row + 1)
            .map_err(|error| format!("FLEX family design_exit row: {error}"))?;
        let time_derivative_chunk = self
            .design_derivative_exit
            .try_row_chunk(row..row + 1)
            .map_err(|error| format!("FLEX family design_derivative_exit row: {error}"))?;
        let marginal_chunk = self
            .marginal_design
            .try_row_chunk(row..row + 1)
            .map_err(|error| format!("FLEX family marginal_design row: {error}"))?;
        let slope_chunk = self
            .slope_layout
            .coefficient_design()
            .try_row_chunk(row..row + 1)
            .map_err(|error| format!("FLEX family slope design row: {error}"))?;
        let entry_row = time_entry_chunk.row(0);
        let exit_row = time_exit_chunk.row(0);
        let derivative_row = time_derivative_chunk.row(0);
        let marginal_row = marginal_chunk.row(0);
        let slope_row = slope_chunk.row(0);

        let mut q0_gradient = vec![0.0; dimension];
        let mut q1_gradient = vec![0.0; dimension];
        let mut qd1_gradient = vec![0.0; dimension];
        let (q0, q1, qd1) = if self.flex_timewiggle_active() {
            let time_tail = self.time_wiggle_range();
            let base_width = time_tail.start;
            let base_range = slices.time.start..slices.time.start + base_width;
            add_coefficient_row(
                &mut q0_gradient,
                &base_range,
                entry_row.slice(s![..base_width]),
                "timewiggle entry base",
            )?;
            add_coefficient_row(
                &mut q1_gradient,
                &base_range,
                exit_row.slice(s![..base_width]),
                "timewiggle exit base",
            )?;
            add_coefficient_row(
                &mut qd1_gradient,
                &base_range,
                derivative_row.slice(s![..base_width]),
                "timewiggle derivative base",
            )?;
            add_coefficient_row(
                &mut q0_gradient,
                &slices.marginal,
                marginal_row,
                "timewiggle entry marginal",
            )?;
            add_coefficient_row(
                &mut q1_gradient,
                &slices.marginal,
                marginal_chunk.row(0),
                "timewiggle exit marginal",
            )?;

            let beta_time = &block_states[0].beta;
            let beta_time_base = beta_time.slice(s![..base_width]);
            let beta_time_wiggle = beta_time.slice(s![time_tail.clone()]);
            let h0 = entry_row.slice(s![..base_width]).dot(&beta_time_base)
                + self.offset_entry[row]
                + block_states[1].eta[row];
            let h1 = exit_row.slice(s![..base_width]).dot(&beta_time_base)
                + self.offset_exit[row]
                + block_states[1].eta[row];
            let d_raw = derivative_row.slice(s![..base_width]).dot(&beta_time_base)
                + self.derivative_offset_exit[row];
            let h0_jet = lifted_coefficient_affine::<J>(
                h0,
                q0_gradient,
                coefficient_direction,
                design_targets_marginal,
                first.entry,
                second.entry,
            );
            let h1_jet = lifted_coefficient_affine::<J>(
                h1,
                q1_gradient,
                coefficient_direction,
                design_targets_marginal,
                first.exit,
                second.exit,
            );
            let d_raw_jet = lifted_coefficient_affine::<J>(
                d_raw,
                qd1_gradient,
                coefficient_direction,
                false,
                first.derivative_exit,
                second.derivative_exit,
            );
            let beta_wiggle_jets: Vec<J> = time_tail
                .clone()
                .map(|local_axis| {
                    coefficient_affine::<J>(
                        beta_time[local_axis],
                        one_hot_coefficient_gradient(dimension, slices.time.start + local_axis),
                        coefficient_direction,
                        false,
                    )
                })
                .collect();
            let (entry_geometry, entry_basis_d5) = self
                .time_wiggle_geometry_with_basis_d5(
                    Array1::from_vec(vec![h0]).view(),
                    beta_time_wiggle,
                )?
                .ok_or_else(|| {
                    "FLEX family timewiggle entry geometry is unavailable".to_string()
                })?;
            let (exit_geometry, exit_basis_d5) = self
                .time_wiggle_geometry_with_basis_d5(
                    Array1::from_vec(vec![h1]).view(),
                    beta_time.slice(s![time_tail]),
                )?
                .ok_or_else(|| "FLEX family timewiggle exit geometry is unavailable".to_string())?;
            let entry_basis =
                TimewiggleBasisDerivativeRows::from_geometry(&entry_geometry, &entry_basis_d5, 0);
            let exit_basis =
                TimewiggleBasisDerivativeRows::from_geometry(&exit_geometry, &exit_basis_d5, 0);
            let q = timewiggle_q_from_basis_derivative_rows(
                &h0_jet,
                &h1_jet,
                &d_raw_jet,
                &beta_wiggle_jets,
                &entry_basis,
                &exit_basis,
                TimewiggleQBaseValues {
                    q0: q_values.q0,
                    q1: q_values.q1,
                    dq1_dh1: exit_geometry.dq_dq0[0],
                },
            )?;
            if q.q0.value().to_bits() != q_values.q0.to_bits()
                || q.q1.value().to_bits() != q_values.q1.to_bits()
                || q.qd1.value().to_bits() != q_values.qd1.to_bits()
            {
                return Err(
                    "FLEX family generic timewiggle q values drifted from the current f64 row"
                        .to_string(),
                );
            }
            (q.q0, q.q1, q.qd1)
        } else {
            add_coefficient_row(&mut q0_gradient, &slices.time, entry_row, "entry time")?;
            add_coefficient_row(&mut q1_gradient, &slices.time, exit_row, "exit time")?;
            add_coefficient_row(
                &mut qd1_gradient,
                &slices.time,
                derivative_row,
                "derivative time",
            )?;
            add_coefficient_row(
                &mut q0_gradient,
                &slices.marginal,
                marginal_row,
                "entry marginal",
            )?;
            add_coefficient_row(
                &mut q1_gradient,
                &slices.marginal,
                marginal_chunk.row(0),
                "exit marginal",
            )?;
            (
                lifted_coefficient_affine::<J>(
                    q_values.q0,
                    q0_gradient,
                    coefficient_direction,
                    design_targets_marginal,
                    first.entry,
                    second.entry,
                ),
                lifted_coefficient_affine::<J>(
                    q_values.q1,
                    q1_gradient,
                    coefficient_direction,
                    design_targets_marginal,
                    first.exit,
                    second.exit,
                ),
                lifted_coefficient_affine::<J>(
                    q_values.qd1,
                    qd1_gradient,
                    coefficient_direction,
                    false,
                    first.derivative_exit,
                    second.derivative_exit,
                ),
            )
        };

        let mut g_gradient = vec![0.0; dimension];
        add_coefficient_row(&mut g_gradient, &slices.slope, slope_row, "slope")?;
        let g = lifted_coefficient_affine::<J>(
            block_states[2].eta[row],
            g_gradient,
            coefficient_direction,
            design_targets_slope,
            0.0,
            0.0,
        );
        let zero =
            || lifted_coefficient_affine::<J>(0.0, vec![0.0; dimension], None, false, 0.0, 0.0);
        let template = zero();
        let mut du = vec![template.clone(); primary.total];
        du[primary.q0] = tangent_jet(&q0);
        du[primary.q1] = tangent_jet(&q1);
        du[primary.qd1] = tangent_jet(&qd1);
        du[primary.g] = tangent_jet(&g);

        if let (Some(primary_range), Some(coefficient_range), Some(beta_h)) = (
            primary.h.as_ref(),
            slices.score_warp.as_ref(),
            self.flex_score_beta(block_states)?,
        ) {
            if primary_range.len() != coefficient_range.len() {
                return Err("FLEX family score-warp primary/coefficient widths differ".to_string());
            }
            for local_axis in 0..primary_range.len() {
                let coefficient_axis = coefficient_range.start + local_axis;
                let coefficient = lifted_coefficient_affine::<J>(
                    beta_h[local_axis],
                    one_hot_coefficient_gradient(dimension, coefficient_axis),
                    coefficient_direction,
                    false,
                    0.0,
                    0.0,
                );
                du[primary_range.start + local_axis] = tangent_jet(&coefficient);
            }
        }
        if let (Some(primary_range), Some(coefficient_range), Some(beta_w)) = (
            primary.w.as_ref(),
            slices.link_dev.as_ref(),
            self.flex_link_beta(block_states)?,
        ) {
            if primary_range.len() != coefficient_range.len() {
                return Err(
                    "FLEX family link-deviation primary/coefficient widths differ".to_string(),
                );
            }
            for local_axis in 0..primary_range.len() {
                let coefficient_axis = coefficient_range.start + local_axis;
                let coefficient = lifted_coefficient_affine::<J>(
                    beta_w[local_axis],
                    one_hot_coefficient_gradient(dimension, coefficient_axis),
                    coefficient_direction,
                    false,
                    0.0,
                    0.0,
                );
                du[primary_range.start + local_axis] = tangent_jet(&coefficient);
            }
        }

        let o_infl = self.influence_index_offset(row, block_states)?;
        if let (Some(primary_axis), Some(coefficient_range), Some(influence)) = (
            primary.infl,
            slices.influence.as_ref(),
            self.influence_absorber.as_ref(),
        ) {
            let mut influence_gradient = vec![0.0; dimension];
            add_coefficient_row(
                &mut influence_gradient,
                coefficient_range,
                influence.row(row),
                "influence",
            )?;
            let influence_jet = lifted_coefficient_affine::<J>(
                o_infl,
                influence_gradient,
                coefficient_direction,
                false,
                0.0,
                0.0,
            );
            du[primary_axis] = tangent_jet(&influence_jet);
        }

        let probit_scale = self.probit_frailty_scale();
        if !probit_scale.is_finite() || probit_scale <= 0.0 {
            return Err(format!(
                "survival marginal-slope FLEX family probit scale must be finite and positive, got {probit_scale}"
            ));
        }
        let scale_ratio = Dual2 {
            v: J::constant(1.0, dimension),
            g: J::constant(first.probit_scale / probit_scale, dimension),
            h: J::constant(second.probit_scale / probit_scale, dimension),
        };
        Ok(FlexFamilyCoefficientJets {
            template,
            q0,
            q1,
            qd1,
            g,
            scale_ratio,
            du,
            o_infl,
        })
    }

    fn flex_family_direction_row_terms_generic<J: FlexCoefficientJet>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        first: FlexFamilyRowDirection,
        second: FlexFamilyRowDirection,
        coefficient_direction: Option<&FlexCoefficientRowDirection<'_>>,
    ) -> Result<FlexFamilyDirectionRowTerms, String> {
        self.ensure_scalar_flex_exact_score_geometry("FLEX family-direction row program")?;
        // This program carries the single time-constant slope primary `g`. A
        // time-wiggle baseline routes its baseline-chart calculus here, so on a
        // follow-up-varying slope running it would differentiate a different
        // model (gam#2767).
        if self.slope_is_follow_up_varying() {
            return Err(
                "survival marginal-slope FLEX family-direction row program evaluates the \
                 time-constant slope frame; a follow-up-varying slope has no baseline-chart \
                 calculus here"
                    .to_string(),
            );
        }
        let expected_blocks = 3
            + usize::from(self.score_warp.is_some())
            + usize::from(self.link_dev.is_some())
            + usize::from(self.influence_absorber.is_some());
        if block_states.len() != expected_blocks {
            return Err(format!(
                "survival marginal-slope FLEX family coefficient map expects {expected_blocks} block states, got {}",
                block_states.len(),
            ));
        }
        let primary = flex_primary_slices(self);
        let slices = block_slices(self, block_states);
        self.validate_flex_family_coefficient_state(
            row,
            block_states,
            &slices,
            first,
            second,
            coefficient_direction,
        )?;
        let jets = self.build_flex_family_coefficient_jets::<J>(
            row,
            block_states,
            &primary,
            &slices,
            first,
            second,
            coefficient_direction,
        )?;
        if survival_derivative_guard_violated(jets.qd1.value(), self.derivative_guard) {
            return Err(SurvivalMarginalSlopeError::MonotonicityViolation {
                reason: format!(
                    "survival marginal-slope monotonicity violated at row {row}: qd1={:.3e} < guard={:.3e}",
                    jets.qd1.value(),
                    self.derivative_guard,
                ),
            }
            .into());
        }

        let g_value = jets.g.value();
        let beta_h = self.flex_score_beta(block_states)?;
        let beta_w = self.flex_link_beta(block_states)?;
        let (a0, _) = self.solve_row_survival_intercept_with_slot(
            jets.q0.value(),
            g_value,
            beta_h,
            beta_w,
            Some((row, SurvivalInterceptSlotKind::Entry)),
        )?;
        let (a1, _) = self.solve_row_survival_intercept_with_slot(
            jets.q1.value(),
            g_value,
            beta_h,
            beta_w,
            Some((row, SurvivalInterceptSlotKind::Exit)),
        )?;
        let entry_cached =
            self.build_cached_partition(row, &primary, a0, g_value, beta_h, beta_w)?;
        let exit_cached = self.build_cached_partition(row, &primary, a1, g_value, beta_h, beta_w)?;
        let evaluate_timepoint =
            |q: &Dual2<J>, a: f64, cached: &CachedPartitionCells| -> Result<_, String> {
                let d_check = self.evaluate_survival_denom_d(row, a, g_value, beta_h, beta_w)?;
                let (obs_coeff, obs_fixed) =
                    observed_fixed_for(self, &primary, row, a, g_value, beta_h, beta_w)?;
                let calibration = calibration_from_cached(cached);
                flex_timepoint_inputs_generic(
                    &jets.template,
                    &jets.g,
                    &jets.du,
                    a,
                    d_check,
                    primary.g,
                    primary.infl,
                    q,
                    &jets.scale_ratio,
                    self.observed_score_projection(row),
                    jets.o_infl,
                    obs_coeff,
                    &obs_fixed,
                    &calibration,
                )
            };
        let (eta0, _, _) = evaluate_timepoint(&jets.q0, a0, &entry_cached)?;
        let (eta1, chi1, d1) = evaluate_timepoint(&jets.q1, a1, &exit_cached)?;
        if !chi1.value().is_finite() || chi1.value() <= 0.0 {
            return Err(SurvivalMarginalSlopeError::NumericalFailure {
                reason: format!(
                    "survival marginal-slope row {row} produced non-positive observed chi1={:.3e}",
                    chi1.value(),
                ),
            }
            .into());
        }
        let output = flex_row_nll(
            &eta0,
            &eta1,
            &chi1,
            &d1,
            &jets.q1,
            &jets.qd1,
            surv_stack(eta0.value())?,
            surv_stack(eta1.value())?,
            self.weights[row],
            self.entry_weight(row),
            self.event[row],
        );
        Ok(FlexFamilyDirectionRowTerms {
            first: output.g.owned_base_terms(),
            second: output.h.owned_base_terms(),
            directional: output.g.owned_directional_terms(),
        })
    }

    /// Evaluate one complete FLEX row under one arbitrary family direction.
    ///
    /// The inner width is the canonical flattened coefficient layout
    /// `time | marginal | slope | score-warp? | link-dev? | influence?`.
    /// Consequently `first.gradient` is the complete family-by-coefficient
    /// mixed-partial row in one evaluation.  This is distinct from a
    /// family-by-design-hyper partial: the latter must use
    /// [`Self::flex_family_design_direction_row_terms`] so `X_psi beta` and
    /// the `X_psi` pullback drift are both represented.
    /// The outer [`Dual2`] owns the supplied family first/second motion. With no
    /// beta direction the row runs as `Dual2<Jet2>`; with one it runs as
    /// `Dual2<Jet3>` and returns the exact directional drift of the first family
    /// value/score/Hessian channel. Baseline offsets, nonlinear time wiggle,
    /// learned probit scale, calibration, moving moments, and the row likelihood
    /// are all evaluated by this one program.
    pub(crate) fn flex_family_direction_row_terms(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        first: FlexFamilyRowDirection,
        second: FlexFamilyRowDirection,
        beta_direction: Option<&Array1<f64>>,
    ) -> Result<FlexFamilyDirectionRowTerms, String> {
        if let Some(beta_direction) = beta_direction {
            let coefficient_direction = FlexCoefficientRowDirection::Beta(beta_direction);
            self.flex_family_direction_row_terms_generic::<Jet3>(
                row,
                block_states,
                first,
                second,
                Some(&coefficient_direction),
            )
        } else {
            self.flex_family_direction_row_terms_generic::<Jet2>(
                row,
                block_states,
                first,
                second,
                None,
            )
        }
    }

    /// Evaluate the derivative of the complete family row channel with respect
    /// to one marginal/slope design coordinate at fixed coefficients.
    ///
    /// `derivative_row` is one row of `X_psi`.  Its Jet3 epsilon part is seeded
    /// with both `X_psi beta` and the coefficient gradient `X_psi`; therefore
    /// `directional` includes `X_psi^T score` and both Hessian pullback-map
    /// drift terms automatically, including their nonlinear time-wiggle
    /// composition.
    pub(crate) fn flex_family_design_direction_row_terms(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        first: FlexFamilyRowDirection,
        second: FlexFamilyRowDirection,
        block: usize,
        derivative_row: &Array1<f64>,
    ) -> Result<FlexFamilyDirectionRowTerms, String> {
        let slices = block_slices(self, block_states);
        let (beta, coefficient_range) = match block {
            1 => (&block_states[1].beta, slices.marginal),
            2 => (&block_states[2].beta, slices.slope),
            _ => {
                return Err(format!(
                    "survival marginal-slope FLEX family design direction supports marginal/slope blocks 1 or 2, got block {block}"
                ));
            }
        };
        let coefficient_direction = FlexCoefficientRowDirection::Design {
            block,
            derivative_row,
            beta,
            coefficient_range,
        };
        self.flex_family_direction_row_terms_generic::<Jet3>(
            row,
            block_states,
            first,
            second,
            Some(&coefficient_direction),
        )
    }
}

#[cfg(test)]
mod moment_engine_tests {
    use super::*;
    use crate::cubic_cell_kernel::DenestedCubicCell;
    use crate::marginal_slope_shared::eval_coeff4_at;
    use super::row_expansion::FlexRowPoint;
    use super::taylor::{Taylor, TaylorLayout};

    impl Jet2 {
        /// The primary `axis` at `x`.
        pub(super) fn primary(x: f64, axis: usize, p: usize) -> Self {
            let mut g = vec![0.0; p];
            if axis < p {
                g[axis] = 1.0;
            }
            Jet2 {
                v: x,
                g,
                h: vec![0.0; p * p],
            }
        }
    }

    impl Jet3 {
        /// Seeded primary: base = `primary(x, axis)`, ε = constant `dir[axis]`.
        pub(super) fn primary(x: f64, axis: usize, p: usize, dir_axis: f64) -> Self {
            Jet3 {
                base: Jet2::primary(x, axis, p),
                eps: Jet2::from_parts(dir_axis, &vec![0.0; p], &[]),
            }
        }
        /// The contracted-third channel `Σ_c ℓ_{abc} dir_c` (the ε-Hessian).
        pub(super) fn contracted_third(&self) -> Vec<f64> {
            self.eps.h.clone()
        }
    }

    #[test]
    fn moving_edge_monomial_flux_is_regular_at_zero_all_orders_932() {
        // With eta=0 the integrand is z^n exp(-z²/2). Its first three
        // derivatives are independent Hermite-polynomial witnesses for the
        // sliver's derivatives through fourth order. Two nested second-order
        // axes also check every mixed channel, not only the top derivative.
        for z in [0.0_f64, 1e-120, -1e-120, 0.25, -0.7] {
            let zero = Jet2::from_parts(0.0, &[0.0], &[0.0]);
            let edge = Dual2 {
                v: Jet2::primary(z, 0, 1),
                g: Jet2::from_parts(1.0, &[0.0], &[0.0]),
                h: zero,
            };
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
                    (flux.v.g[0], expected[0]),
                    (flux.v.h[0], expected[1]),
                    (flux.g.v, expected[0]),
                    (flux.g.g[0], expected[1]),
                    (flux.g.h[0], expected[2]),
                    (flux.h.v, expected[1]),
                    (flux.h.g[0], expected[2]),
                    (flux.h.h[0], expected[3]),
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

    #[test]
    fn dual2_flexjet_scales_runtime_channels_by_total_homogeneous_order() {
        let factors = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0];
        let original = Dual2 {
            v: Jet2::from_parts(1.0, &[2.0, 3.0], &[4.0, 5.0, 6.0, 7.0]),
            g: Jet2::from_parts(8.0, &[9.0, 10.0], &[11.0, 12.0, 13.0, 14.0]),
            h: Jet2::from_parts(15.0, &[16.0, 17.0], &[18.0, 19.0, 20.0, 21.0]),
        };
        let scaled = original.scale_homogeneous_orders(factors);
        let assert_part = |actual: &Jet2, expected: &Jet2, outer_order: usize| {
            assert_eq!(actual.v, factors[outer_order] * expected.v);
            for axis in 0..expected.g.len() {
                assert_eq!(actual.g[axis], factors[outer_order + 1] * expected.g[axis]);
            }
            for axis in 0..expected.h.len() {
                assert_eq!(actual.h[axis], factors[outer_order + 2] * expected.h[axis]);
            }
        };
        assert_eq!(<Dual2<Jet2> as FlexJet>::ORDER, 4);
        assert_part(&scaled.v, &original.v, 0);
        assert_part(&scaled.g, &original.g, 1);
        assert_part(&scaled.h, &original.h, 2);
    }

    #[test]
    fn generic_q_jet_carries_exact_beta_family_calibration_channels() {
        let q = 0.37;
        let zero = Jet2::from_parts(0.0, &[0.0], &[]);
        let template = Dual2 {
            v: zero.clone(),
            g: zero.clone(),
            h: zero.clone(),
        };
        // q = q0 + beta + theta: independent unit inner-beta and outer-family
        // directions, with no curvature in the input chart itself.
        let q_jet = Dual2 {
            v: Jet2::primary(q, 0, 1),
            g: Jet2::from_parts(1.0, &[0.0], &[]),
            h: zero,
        };
        let scale_ratio = const_jet_like(&template, 1.0);
        let residual =
            calibration_residual_jet(
                &template,
                &template,
                0,
                std::slice::from_ref(&template),
                &q_jet,
                &scale_ratio,
                &CalibrationJetInputs::Cells(Vec::new()),
            );
        let phi = crate::probability::normal_pdf(q);
        let expected = [
            -phi,
            q * phi,
            (1.0 - q * q) * phi,
            (q * q * q - 3.0 * q) * phi,
        ];
        let check = |actual: f64, wanted: f64, channel: &str| {
            let tolerance = 256.0 * f64::EPSILON * (1.0 + actual.abs().max(wanted.abs()));
            assert!(
                (actual - wanted).abs() <= tolerance,
                "{channel}: actual={actual:.17e}, wanted={wanted:.17e}, tolerance={tolerance:.3e}"
            );
        };
        check(residual.v.v, 0.0, "value");
        check(residual.v.g[0], expected[0], "beta first");
        check(residual.v.h[0], expected[1], "beta second");
        check(residual.g.v, expected[0], "family first");
        check(residual.g.g[0], expected[1], "family-beta");
        check(residual.g.h[0], expected[2], "family-beta-beta");
        check(residual.h.v, expected[1], "family second");
        check(residual.h.g[0], expected[2], "family-family-beta");
        check(residual.h.h[0], expected[3], "family-family-beta-beta");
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

    // ── §C: observed cell-coefficient jets + eta/chi point-eval (Phase C core) ──
    //
    // The observed cell coefficients `coeff[k]` are a smooth function of the
    // intercept `a(θ)` and the slope `b` (= the `g` primary), with the score-warp
    // (`h`) and link-dev (`w`) channels entering linearly on top. Their full
    // bivariate Taylor in `(a,b)` is exactly the `observed_denested_cell_partials`
    // pack (`dc_da…dc_dbbb`). Composing that Taylor with the intercept jet `a_jet`
    // and the slope jet `b_jet` (both carrying their θ-derivatives) yields each
    // `coeff[k]` AS a jet — so `eta = Σ_k coeff[k]·z_obs^k` and `chi = Σ_k
    // dc_da[k]·z_obs^k` (point-evals at the fixed observation `z_obs`) carry their
    // exact θ-derivatives.

    /// One observed cell coefficient `coeff[k]` as a jet: the bivariate `(a,b)`
    /// Taylor (up to 3rd order, matching the `dc_d{a,b}…` pack) composed with the
    /// intercept tangent `da` and slope tangent `db` jets. Terms with a 0/6/2/… are
    /// the multinomial Taylor weights `coeff + Σ (1/(i!j!)) ∂^{i+j}coeff/∂a^i∂b^j ·
    /// da^i db^j`.
    fn observed_coeff_component_jet<J: FlexJet>(
        template: &J,
        k: usize,
        coeff: [f64; 4],
        dc_da: [f64; 4],
        dc_db: [f64; 4],
        dc_daa: [f64; 4],
        dc_dab: [f64; 4],
        dc_dbb: [f64; 4],
        dc_daaa: [f64; 4],
        dc_daab: [f64; 4],
        dc_dabb: [f64; 4],
        dc_dbbb: [f64; 4],
        da: &J,
        db: &J,
    ) -> J {
        let dada = da.mul(da);
        let dadb = da.mul(db);
        let dbdb = db.mul(db);
        let mut c = const_jet_like(template, coeff[k]);
        c = c.add(&da.scale(dc_da[k])).add(&db.scale(dc_db[k]));
        c = c
            .add(&dada.scale(0.5 * dc_daa[k]))
            .add(&dadb.scale(dc_dab[k]))
            .add(&dbdb.scale(0.5 * dc_dbb[k]));
        let inv6 = 1.0 / 6.0;
        let half = 0.5;
        c = c
            .add(&dada.mul(da).scale(inv6 * dc_daaa[k]))
            .add(&dada.mul(db).scale(half * dc_daab[k]))
            .add(&dadb.mul(db).scale(half * dc_dabb[k]))
            .add(&dbdb.mul(db).scale(inv6 * dc_dbbb[k]));
        c
    }

    /// The observed cell-coefficient partial pack (`coeff`/`dc_d{a,b}…/dbbb`) passed
    /// through `observed_denested_cell_partials`, bundled so the generic eta/chi
    /// builder stays under the argument-count gate.
    struct ObservedCoeffPack {
        coeff: [f64; 4],
        dc_da: [f64; 4],
        dc_db: [f64; 4],
        dc_daa: [f64; 4],
        dc_dab: [f64; 4],
        dc_dbb: [f64; 4],
        dc_daaa: [f64; 4],
        dc_daab: [f64; 4],
        dc_dabb: [f64; 4],
        dc_dbbb: [f64; 4],
    }

    /// Phase C-complete (generic order): the observed timepoint `eta` and `chi` as
    /// jets at ANY `FlexJet` order, from the intercept jet `a_jet` (carrying its
    /// θ-derivatives to that order) and the slope jet `b_jet`, the observed
    /// cell-coefficient pack, and pre-built score-warp(`h`)/link-dev(`w`) `rho`/`tau`
    /// channel jets. `eta`/`chi` carry their exact θ-derivatives by composing the
    /// coefficients' bivariate `(a,b)` Taylor with the intercept/slope jets, then
    /// adding the linear `h`/`w`/`infl` channels.
    ///
    /// `rho_jet`/`tau_jet` are the already-seeded jets carrying the linear `h`/`w`/
    /// `infl` channels' θ-dependence on their own primaries (the caller builds them
    /// at the correct order with the right directional seeds — order-specific
    /// seeding context lives at the call site, not here). `eta += rho_jet`,
    /// `chi += tau_jet`.
    fn flex_timepoint_eta_chi<J: FlexJet>(
        a_jet: &J,
        b_jet: &J,
        z_obs: f64,
        o_infl: f64,
        pack: &ObservedCoeffPack,
        rho_jet: &J,
        tau_jet: &J,
    ) -> (J, J) {
        let da = tangent_jet(a_jet);
        let db = tangent_jet(b_jet);
        let zero4 = [0.0_f64; 4];

        // eta coefficients: the coeff pack composed with (da, db).
        let coeff_jets: [J; 4] = std::array::from_fn(|k| {
            observed_coeff_component_jet(
                a_jet,
                k,
                pack.coeff,
                pack.dc_da,
                pack.dc_db,
                pack.dc_daa,
                pack.dc_dab,
                pack.dc_dbb,
                pack.dc_daaa,
                pack.dc_daab,
                pack.dc_dabb,
                pack.dc_dbbb,
                &da,
                &db,
            )
        });
        let eta = add_const(&eval_coeff_jet_at(&coeff_jets, z_obs), o_infl).add(rho_jet);

        // chi = ∂eta/∂a coefficients = the dc_da pack, whose own (a,b)-Taylor is the
        // once-`a`-shifted pack (dc_daa as ∂/∂a, dc_dab as ∂/∂b, dc_daaa/daab/dabb as
        // the seconds; the dc_da pack carries no third-order term, so those are 0).
        let chi_jets: [J; 4] = std::array::from_fn(|k| {
            observed_coeff_component_jet(
                a_jet,
                k,
                pack.dc_da,
                pack.dc_daa,
                pack.dc_dab,
                pack.dc_daaa,
                pack.dc_daab,
                pack.dc_dabb,
                zero4,
                zero4,
                zero4,
                zero4,
                &da,
                &db,
            )
        });
        let chi = eval_coeff_jet_at(&chi_jets, z_obs).add(tau_jet);

        (eta, chi)
    }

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
            let layout = SharedTaylorLayout::default();
            let theta = Taylor::<5>::variable(layout.get_or_init(|| TaylorLayout::new(1)), 1, 0, 0.0);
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
                    row.fifth(&along, &along)[0][[0, 0]],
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

    /// #932 item-2 Phase C: the generic `flex_timepoint_eta_chi<J>` builder must
    /// reproduce `eta = eval_coeff4_at(coeff, z) + o_infl + rho` and `chi =
    /// eval_coeff4_at(dc_da, z) + tau` on the VALUE channel, and the a/b θ-motion
    /// on the gradient channel vs a central finite difference of the same scalar
    /// expression along a smooth `(a,b)` family. Pins the bivariate-Taylor compose
    /// + the linear rho/tau add at `Jet2`.
    #[test]
    fn flex_timepoint_eta_chi_value_and_grad_932() {
        let z_obs = 0.7_f64;
        let o_infl = 0.05_f64;
        let pack = ObservedCoeffPack {
            coeff: [0.2, -0.3, 0.15, 0.05],
            dc_da: [1.1, 0.2, 0.03, 0.0],
            dc_db: [0.4, 1.05, 0.1, 0.02],
            dc_daa: [0.07, 0.02, 0.0, 0.0],
            dc_dab: [0.2, 0.09, 0.01, 0.0],
            dc_dbb: [0.11, 0.04, 0.005, 0.0],
            dc_daaa: [0.003, 0.0, 0.0, 0.0],
            dc_daab: [0.006, 0.001, 0.0, 0.0],
            dc_dabb: [0.004, 0.002, 0.0, 0.0],
            dc_dbbb: [0.008, 0.001, 0.0, 0.0],
        };
        // Single-primary family θ: a(θ)=a0+θ·a_u, b(θ)=b0+θ·b_u.
        let a0 = 0.3_f64;
        let b0 = 1.2_f64;
        let a_u = 0.25_f64;
        let b_u = -0.4_f64;
        let p = 1usize;
        let a_jet = Jet2::from_parts(a0, &[a_u], &[]);
        let b_jet = Jet2::from_parts(b0, &[b_u], &[]);
        // No rho/tau channels for this probe.
        let zero = Jet2::from_parts(0.0, &vec![0.0; p], &[]);
        let (eta, chi) = flex_timepoint_eta_chi(&a_jet, &b_jet, z_obs, o_infl, &pack, &zero, &zero);

        // Scalar reference: eta(a,b) = Σ_k c_k(a,b) z^k, c_k composed from the
        // bivariate Taylor of the pack about (a0,b0).
        let coeff_scalar = |da: f64, db: f64| -> [f64; 4] {
            std::array::from_fn(|k| {
                pack.coeff[k]
                    + pack.dc_da[k] * da
                    + pack.dc_db[k] * db
                    + 0.5 * pack.dc_daa[k] * da * da
                    + pack.dc_dab[k] * da * db
                    + 0.5 * pack.dc_dbb[k] * db * db
                    + pack.dc_daaa[k] * da * da * da / 6.0
                    + 0.5 * pack.dc_daab[k] * da * da * db
                    + 0.5 * pack.dc_dabb[k] * da * db * db
                    + pack.dc_dbbb[k] * db * db * db / 6.0
            })
        };
        let eta_scalar = |theta: f64| -> f64 {
            let c = coeff_scalar(a_u * theta, b_u * theta);
            eval_coeff4_scalar(&c, z_obs) + o_infl
        };
        let chi_scalar = |theta: f64| -> f64 {
            let dc = coeff_scalar_da(&pack, a_u * theta, b_u * theta);
            eval_coeff4_scalar(&dc, z_obs)
        };
        assert!(
            (eta.value() - eta_scalar(0.0)).abs() <= 1e-12 * (1.0 + eta_scalar(0.0).abs()),
            "eta value {} != {}",
            eta.value(),
            eta_scalar(0.0)
        );
        assert!(
            (chi.value() - chi_scalar(0.0)).abs() <= 1e-12 * (1.0 + chi_scalar(0.0).abs()),
            "chi value {} != {}",
            chi.value(),
            chi_scalar(0.0)
        );
        let h = 1e-6_f64;
        let eta_fd = (eta_scalar(h) - eta_scalar(-h)) / (2.0 * h);
        let chi_fd = (chi_scalar(h) - chi_scalar(-h)) / (2.0 * h);
        assert!(
            (eta.g[0] - eta_fd).abs() <= 1e-5 * (1.0 + eta_fd.abs()),
            "eta grad {} != FD {}",
            eta.g[0],
            eta_fd
        );
        assert!(
            (chi.g[0] - chi_fd).abs() <= 1e-5 * (1.0 + chi_fd.abs()),
            "chi grad {} != FD {}",
            chi.g[0],
            chi_fd
        );
    }

    /// Scalar Horner `Σ_k c[k] z^k` (the `f64` image of `eval_coeff4_at`).
    fn eval_coeff4_scalar(c: &[f64; 4], z: f64) -> f64 {
        let mut acc = 0.0;
        for &ck in c.iter().rev() {
            acc = acc * z + ck;
        }
        acc
    }

    /// Scalar `∂_a coeff` Taylor (the dc_da pack composed about (a0,b0)) — the
    /// reference for `chi`'s value/grad in the test above.
    fn coeff_scalar_da(pack: &ObservedCoeffPack, da: f64, db: f64) -> [f64; 4] {
        std::array::from_fn(|k| {
            pack.dc_da[k]
                + pack.dc_daa[k] * da
                + pack.dc_dab[k] * db
                + 0.5 * pack.dc_daaa[k] * da * da
                + pack.dc_daab[k] * da * db
                + 0.5 * pack.dc_dabb[k] * db * db
        })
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

        let seeded = |x: f64, vel: f64| {
            let g = vec![vel];
            Jet2::from_parts(x, &g, &[])
        };
        let a_jet = seeded(a0, a_u);
        let da = tangent_jet(&a_jet);
        // du[u] = value-0 tangent carrying velocity v[u] in slot 0.
        let du: Vec<Jet2> = (0..p).map(|u| seeded(0.0, v[u])).collect();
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
                (jets[k].g[0] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "c_{k} grad {} != FD {}",
                jets[k].g[0],
                fd
            );
        }

        // gam#932 g-DIAGONAL Hessian: with each primary in its OWN slot, the cell
        // coefficient jet's `Hess[g,g] = ∂²c/∂b²` MUST equal `coeff_bu[g] = dc_dbb`
        // EXACTLY — NOT `2·dc_dbb`. The pre-fix `coeff_bu[g]·db·du[g]` term gave
        // `dc_dbb·db²` whose Jet2 Hessian is `2·dc_dbb` (mul's symmetric 2×); the
        // ½-factorial fix restores the true second partial. (`da` here is a pure
        // intercept perturbation with NO primary grad, so it does not leak into the
        // g-slot Hessian — isolating `∂²c/∂b²` cleanly.)
        let da_iso = Jet2::from_parts(0.0, &vec![0.0; p], &[]);
        let du_iso: Vec<Jet2> = (0..p).map(|u| Jet2::primary(0.0, u, p)).collect();
        let ab_iso = ab_monomials(&da_iso, &du_iso[g_axis]);
        let jets_iso = cell_coeff_jets(base_c, &fixed, g_axis, &ab_iso, &du_iso);
        for k in 0..4 {
            let hgg = jets_iso[k].h[g_axis * p + g_axis];
            assert!(
                (hgg - fixed.coeff_bu[g_axis][k]).abs()
                    <= 1e-12 * (1.0 + fixed.coeff_bu[g_axis][k].abs()),
                "c_{k} Hess[g,g] {} != dc_dbb {} (2× = the pre-fix g-diagonal bug)",
                hgg,
                fixed.coeff_bu[g_axis][k]
            );
        }
    }

    /// #932 item-2 Phase C STEP 1: `flex_timepoint_d_cell` (the per-cell density
    /// normalization `D_cell = INV_TWO_PI·Σ_k χ_k·M_k`) must reproduce the value
    /// `INV_TWO_PI·Σ_k dc_da[k]·M_k` and the θ-gradient `d_u` (the hand
    /// `survival_flex_base_d_u` quantity) vs a central FD of the same scalar `D(θ)`
    /// on a smooth intercept-only family `a(θ)=a0+θ` with FIXED edges (isolates
    /// the interior coefficient motion + the M_k `e^{−Δq}` `−χηη_u` term — the edge
    /// flux is exercised by the moving-edge `base_moment_jets` tests). The cell's
    /// `c_k` and `dc_da_k` move with `a` per the chosen `dc_daa`/`dc_daaa` pack.
    #[test]
    fn flex_timepoint_d_cell_value_and_grad_932() {
        use crate::cubic_cell_kernel::evaluate_cell_moments;

        let zl = -1.1_f64;
        let zr = 1.6_f64;
        // a-only family: c_k and dc_da_k are cubic/quadratic in θ via the pack.
        let c_base = [0.2_f64, -0.3, 0.18, 0.06];
        let dc_da = [1.05_f64, 0.22, 0.04, 0.0];
        let dc_daa = [0.08_f64, 0.03, 0.0, 0.0];
        let dc_daaa = [0.004_f64, 0.0, 0.0, 0.0];
        let cell_at = |theta: f64| {
            let c: [f64; 4] = std::array::from_fn(|k| {
                c_base[k]
                    + dc_da[k] * theta
                    + 0.5 * dc_daa[k] * theta * theta
                    + dc_daaa[k] * theta * theta * theta / 6.0
            });
            DenestedCubicCell {
                left: zl,
                right: zr,
                c0: c[0],
                c1: c[1],
                c2: c[2],
                c3: c[3],
            }
        };
        let dc_da_at = |theta: f64| -> [f64; 4] {
            std::array::from_fn(|k| dc_da[k] + dc_daa[k] * theta + 0.5 * dc_daaa[k] * theta * theta)
        };
        let max_degree = 10usize;
        let moments_at = |theta: f64| -> Vec<f64> {
            evaluate_cell_moments(cell_at(theta), max_degree)
                .expect("numeric cell moments")
                .moments
                .into_vec()
        };
        let d_scalar = |theta: f64| -> f64 {
            let m = moments_at(theta);
            let chi = dc_da_at(theta);
            let mut acc = 0.0;
            for k in 0..4 {
                acc += chi[k] * m[k];
            }
            acc * std::f64::consts::TAU.recip()
        };

        // Jet build: single primary (slot 0) = the intercept axis, velocity 1.
        let seeded = |x: f64, vel: f64| Jet2::from_parts(x, &[vel], &[]);
        let cell0 = cell_at(0.0);
        let c_jets = [
            seeded(cell0.c0, dc_da[0]),
            seeded(cell0.c1, dc_da[1]),
            seeded(cell0.c2, dc_da[2]),
            seeded(cell0.c3, dc_da[3]),
        ];
        // chi_jets carry dc_da value + dc_daa motion (a-only family).
        let dc_da0 = dc_da_at(0.0);
        let chi_jets = [
            seeded(dc_da0[0], dc_daa[0]),
            seeded(dc_da0[1], dc_daa[1]),
            seeded(dc_da0[2], dc_daa[2]),
            seeded(dc_da0[3], dc_daa[3]),
        ];
        let template = seeded(0.0, 0.0);
        let numeric0 = moments_at(0.0);
        let d_jet = flex_timepoint_d_cell(&template, &c_jets, &chi_jets, None, None, &numeric0);

        assert!(
            (d_jet.value() - d_scalar(0.0)).abs() <= 1e-10 * (1.0 + d_scalar(0.0).abs()),
            "D value {} != {}",
            d_jet.value(),
            d_scalar(0.0)
        );
        let h = 1e-6_f64;
        let fd = (d_scalar(h) - d_scalar(-h)) / (2.0 * h);
        assert!(
            (d_jet.g[0] - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
            "D grad (d_u) {} != FD {}",
            d_jet.g[0],
            fd
        );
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
        let seeded = |x: f64, vel: f64| {
            let g = vec![vel];
            Jet2::from_parts(x, &g, &[])
        };
        let a_jet = seeded(0.3, a_u);
        let da = tangent_jet(&a_jet);
        let du: Vec<Jet2> = (0..p).map(|u| seeded(0.0, v[u])).collect();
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
                (chi[k].g[0] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "chi_{k} grad {} != FD {}",
                chi[k].g[0],
                fd
            );
        }
    }
    // ── §3c: real-family finite-difference and nested-dual gates ──────────────
    /// A minimal g-only survival marginal-slope family for the §3c directional gates:
    /// scalar score covariance, raw `z`, a 1-col marginal + 1-col slope design, no
    /// score-warp/link-dev/wiggle/absorber. Deterministic synthetic data.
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
            influence_absorber: None,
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

    /// A partition built for an order-four reader and one built for an order-five one hold, for every cell and every moment an
    /// order-four reader indexes, the same moments within the non-affine ladder's
    /// certified band of both runs, `NON_AFFINE_LADDER_RTOL·max_{k≤d}|M_k|` summed over
    /// the two. The band comes from each run's own moments. The ladder certifies a
    /// rung against the largest slot through `d`, so the low moments are not
    /// bit-identical across degrees, and the fixture must reach a cell where they move.
    #[test]
    fn order_four_partition_moments_agree_across_degrees_within_the_ladder_band_932() {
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
            // The affine-tail memo serves a higher-degree state truncated to a lower
            // degree, which would make the two builds agree by construction.
            crate::cubic_cell_kernel::reset_tail_cell_moment_cache();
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
        let max_abs = |moments: &[f64]| moments.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut moved = 0usize;
        let mut worst_fraction = 0.0_f64;
        for (index, (low, high)) in derived.iter().zip(&wider).enumerate() {
            let (cell_low, cell_high) = (low.partition_cell.cell, high.partition_cell.cell);
            assert!(
                cell_low.left.to_bits() == cell_high.left.to_bits()
                    && cell_low.right.to_bits() == cell_high.right.to_bits(),
                "cell {index} changed its interval with the degree"
            );
            let band = crate::cubic_cell_kernel::NON_AFFINE_LADDER_RTOL
                * (max_abs(&low.state.moments) + max_abs(&high.state.moments));
            for k in 0..=four {
                let (at_derived, at_wider) = (low.state.moments[k], high.state.moments[k]);
                if at_derived.to_bits() == at_wider.to_bits() {
                    continue;
                }
                moved += 1;
                let gap = (at_derived - at_wider).abs();
                worst_fraction = worst_fraction.max(gap / band);
                assert!(
                    gap <= band,
                    "cell {index} moment M_{k}: {at_derived:e} at degree \
                     {four} vs {at_wider:e} at degree \
                     {five}, gap {gap:e} above the ladder band {band:e}"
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
            "the fixture must reach a cell whose ladder rung moves with the degree, or the band \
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
            let layout = SharedTaylorLayout::default();
            let shared = layout.get_or_init(|| TaylorLayout::new(p));
            let (h, w) = (block(&theta, &primary.h), block(&theta, &primary.w));
            let point = FlexRowPoint {
                q: [0.0, q1, 1.0],
                slope: theta[primary.g],
                beta_h: h.as_ref(),
                beta_w: w.as_ref(),
                o_infl: 0.0,
            };
            let expansion = family
                .flex_timepoint_expansion::<4>(
                    shared,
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

    /// A row's expansion has the value, the gradient, the Hessian and the contracted third
    /// derivative of the same program on nested jets, which lift the intercept by one pass over the
    /// cells per order.
    #[test]
    fn row_expansion_matches_the_row_program_on_nested_jets() {
        let family = make_ghw_flex_family(16);
        let primary = flex_primary_slices(&family);
        let p = primary.total;
        let length = |range: &Option<std::ops::Range<usize>>| range.as_ref().map_or(0, |r| r.len());
        let beta_h = Array1::from_shape_fn(length(&primary.h), |i| 0.1 + 0.05 * i as f64);
        let beta_w = Array1::from_shape_fn(length(&primary.w), |i| -0.08 + 0.04 * i as f64);
        let (bh, bw) = (Some(&beta_h), Some(&beta_w));
        let direction = Array1::from_shape_fn(p, |c| 0.12 + 0.04 * c as f64 - 0.3 * (c % 2) as f64);
        let mut events = [false; 2];
        for row in [3usize, 6, 7, 9] {
            let (q0, q1, qd1, slope) = (family.offset_entry[row], family.offset_exit[row], 0.6, 0.2);
            let point = FlexRowPoint { q: [q0, q1, qd1], slope, beta_h: bh, beta_w: bw, o_infl: 0.03 };
            let du: Vec<Jet3> = (0..p).map(|u| Jet3::primary(0.0, u, p, direction[u])).collect();
            let timepoint = |q: f64, axis: usize| {
                let (a, _) = family
                    .solve_row_survival_intercept_with_slot(q, slope, bh, bw, None)
                    .expect("intercept");
                let cached = family
                    .build_cached_partition(row, &primary, a, slope, bh, bw)
                    .expect("partition");
                let density =
                    family.evaluate_survival_denom_d(row, a, slope, bh, bw).expect("density");
                let (observed, fixed) =
                    observed_fixed_for(&family, &primary, row, a, slope, bh, bw).expect("observed");
                flex_timepoint_inputs_generic(
                    &du[0].constant_like(0.0),
                    &du[primary.g].with_value(slope),
                    &du,
                    a,
                    density,
                    primary.g,
                    primary.infl,
                    &du[axis].with_value(q),
                    &du[0].constant_like(1.0),
                    family.observed_score_projection(row),
                    point.o_infl,
                    observed,
                    &fixed,
                    &calibration_from_cached(&cached),
                )
                .expect("nested timepoint")
            };
            let (eta0, _, _) = timepoint(q0, primary.q0);
            let (eta1, chi1, d1) = timepoint(q1, primary.q1);
            let nested = flex_row_nll(
                &eta0,
                &eta1,
                &chi1,
                &d1,
                &du[primary.q1].with_value(q1),
                &du[primary.qd1].with_value(qd1),
                surv_stack(eta0.value()).unwrap(),
                surv_stack(eta1.value()).unwrap(),
                family.weights[row],
                family.entry_weight(row),
                family.event[row],
            );
            let expansion =
                family.flex_row_derivatives_at::<3>(row, &primary, &point).expect("expansion");
            let constant = family.weights[row] * family.event[row] * std::f64::consts::TAU.ln();
            events[usize::from(family.event[row] > 0.0)] = true;
            for (label, ours, theirs) in [
                ("value", vec![expansion.value()], vec![nested.value() + constant]),
                ("gradient", expansion.gradient().to_vec(), nested.base.g.clone()),
                ("Hessian", expansion.hessian().into_iter().collect(), nested.base.h.clone()),
                ("third", expansion.third(&direction).into_iter().collect(), nested.contracted_third()),
            ] {
                let scale = theirs.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
                assert_eq!(ours.len(), theirs.len());
                for (a, b) in ours.iter().zip(&theirs) {
                    assert!((a - b).abs() <= 1e-9 * scale, "row {row} {label}: {a} {b} of {scale}");
                }
            }
        }
        assert_eq!(events, [true, true], "the rows must cover both event states");
    }

    fn make_complete_family_map_fixture() -> (SurvivalMarginalSlopeFamily, Vec<ParameterBlockState>)
    {
        let mut family = make_ghw_flex_family(1);
        let knots = Array1::from(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        let degree = 3usize;
        let wiggle_width = time_wiggle_basis_ncols(&knots, degree).expect("timewiggle basis width");
        let time_width = 1 + wiggle_width;
        let mut entry_design = Array2::zeros((1, time_width));
        let mut exit_design = Array2::zeros((1, time_width));
        let mut derivative_design = Array2::zeros((1, time_width));
        entry_design[[0, 0]] = 0.25;
        exit_design[[0, 0]] = 0.45;
        derivative_design[[0, 0]] = 0.15;
        family.design_entry = DesignMatrix::from(entry_design);
        family.design_exit = DesignMatrix::from(exit_design);
        family.design_derivative_exit = DesignMatrix::from(derivative_design);
        family.offset_entry = Arc::new(Array1::from(vec![0.20]));
        family.offset_exit = Arc::new(Array1::from(vec![0.35]));
        family.derivative_offset_exit = Arc::new(Array1::from(vec![0.80]));
        family.marginal_design = DesignMatrix::from(
            Array2::from_shape_vec((1, 1), vec![0.30]).expect("marginal fixture shape"),
        );
        family.slope_layout = DesignMatrix::from(
            Array2::from_shape_vec((1, 1), vec![0.40]).expect("slope fixture shape"),
        )
        .into();
        family.influence_absorber = Some(
            Array2::from_shape_vec((1, 2), vec![0.20, -0.15]).expect("influence fixture shape"),
        );
        family.time_wiggle_knots = Some(knots);
        family.time_wiggle_degree = Some(degree);
        family.time_wiggle_ncols = wiggle_width;
        family.event = Arc::new(Array1::from(vec![1.0]));
        family.weights = Arc::new(Array1::from(vec![0.9]));
        family.z =
            Arc::new(Array2::from_shape_vec((1, 1), vec![0.2]).expect("score fixture shape"));
        family.gaussian_frailty_sd = Some(0.6);

        let mut beta_time = Array1::zeros(time_width);
        beta_time[0] = 0.10;
        for local in 0..wiggle_width {
            beta_time[1 + local] = 0.006 + 0.002 * local as f64;
        }
        let beta_marginal = Array1::from(vec![0.12]);
        let beta_slope = Array1::from(vec![0.20]);
        let score_width = family
            .score_warp
            .as_ref()
            .expect("score runtime")
            .basis_dim();
        let link_width = family.link_dev.as_ref().expect("link runtime").basis_dim();
        let beta_score =
            Array1::from_iter((0..score_width).map(|axis| 0.004 * (1.0 + axis as f64)));
        let beta_link = Array1::from_iter((0..link_width).map(|axis| -0.003 + 0.001 * axis as f64));
        let beta_influence = Array1::from(vec![0.03, -0.02]);
        let time_eta = family.design_exit.dot_row(0, &beta_time) + family.offset_exit[0];
        let marginal_eta = family.marginal_design.dot_row(0, &beta_marginal);
        let slope_eta = family
            .slope_layout
            .coefficient_design()
            .dot_row(0, &beta_slope);
        let states = vec![
            ParameterBlockState {
                beta: beta_time,
                eta: Array1::from(vec![time_eta]),
            },
            ParameterBlockState {
                beta: beta_marginal,
                eta: Array1::from(vec![marginal_eta]),
            },
            ParameterBlockState {
                beta: beta_slope,
                eta: Array1::from(vec![slope_eta]),
            },
            ParameterBlockState {
                beta: beta_score,
                eta: Array1::zeros(1),
            },
            ParameterBlockState {
                beta: beta_link,
                eta: Array1::zeros(1),
            },
            ParameterBlockState {
                beta: beta_influence,
                eta: Array1::zeros(1),
            },
        ];
        (family, states)
    }

    #[test]
    fn complete_family_map_owns_every_coefficient_block_and_log_sigma_scale_stack() {
        let (family, states) = make_complete_family_map_fixture();
        let primary = flex_primary_slices(&family);
        let slices = block_slices(&family, &states);
        let sigma = family.gaussian_frailty_sd.expect("fixture sigma");
        let sigma2 = sigma * sigma;
        let alpha = sigma2 / (1.0 + sigma2);
        let scale = family.probit_frailty_scale();
        let first = FlexFamilyRowDirection {
            entry: 0.07,
            exit: -0.04,
            derivative_exit: 0.03,
            probit_scale: -scale * alpha,
        };
        let second = FlexFamilyRowDirection {
            entry: -0.02,
            exit: 0.05,
            derivative_exit: -0.01,
            probit_scale: scale * alpha * (3.0 * alpha - 2.0),
        };
        let jets = family
            .build_flex_family_coefficient_jets::<Jet2>(
                0, &states, &primary, &slices, first, second, None,
            )
            .expect("complete family coefficient map");
        let q = family
            .row_dynamic_q_geometry(0, &states)
            .expect("analytic dynamic q geometry");
        let check = |actual: f64, expected: f64, channel: &str| {
            let tolerance = 1024.0 * f64::EPSILON * (1.0 + actual.abs().max(expected.abs()));
            assert!(
                (actual - expected).abs() <= tolerance,
                "{channel}: actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.3e}"
            );
        };
        for local in 0..slices.time.len() {
            let axis = slices.time.start + local;
            check(jets.q0.v.g[axis], q.dq0_time[local], "q0 time");
            check(jets.q1.v.g[axis], q.dq1_time[local], "q1 time");
            check(jets.qd1.v.g[axis], q.dqd1_time[local], "qd1 time");
        }
        for local in 0..slices.marginal.len() {
            let axis = slices.marginal.start + local;
            check(jets.q0.v.g[axis], q.dq0_marginal[local], "q0 marginal");
            check(jets.q1.v.g[axis], q.dq1_marginal[local], "q1 marginal");
            check(jets.qd1.v.g[axis], q.dqd1_marginal[local], "qd1 marginal");
        }
        assert_eq!(
            jets.g.v.g[slices.slope.start],
            family.slope_layout.coefficient_design().to_dense()[[0, 0]],
        );
        let h_primary = primary.h.as_ref().expect("score primary").start;
        let h_coefficient = slices.score_warp.as_ref().expect("score slice").start;
        assert_eq!(jets.du[h_primary].v.g[h_coefficient], 1.0);
        let w_primary = primary.w.as_ref().expect("link primary").start;
        let w_coefficient = slices.link_dev.as_ref().expect("link slice").start;
        assert_eq!(jets.du[w_primary].v.g[w_coefficient], 1.0);
        let influence_primary = primary.infl.expect("influence primary");
        let influence_range = slices.influence.as_ref().expect("influence slice");
        assert_eq!(jets.du[influence_primary].v.g[influence_range.start], 0.20);
        assert_eq!(
            jets.du[influence_primary].v.g[influence_range.start + 1],
            -0.15
        );
        assert_eq!(jets.scale_ratio.v.value(), 1.0);
        check(jets.scale_ratio.g.value(), -alpha, "ds/s");
        check(
            jets.scale_ratio.h.value(),
            alpha * (3.0 * alpha - 2.0),
            "d2s/s",
        );
        assert!(jets.scale_ratio.g.g.iter().all(|value| *value == 0.0));
        assert!(jets.scale_ratio.h.h.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn complete_family_row_dual2_jet2_and_jet3_share_channels_without_fd() {
        let (family, states) = make_complete_family_map_fixture();
        let slices = block_slices(&family, &states);
        let scale = family.probit_frailty_scale();
        let first = FlexFamilyRowDirection {
            entry: 0.04,
            exit: -0.03,
            derivative_exit: 0.02,
            probit_scale: -0.08 * scale,
        };
        let second = FlexFamilyRowDirection {
            entry: -0.01,
            exit: 0.025,
            derivative_exit: 0.015,
            probit_scale: 0.03 * scale,
        };
        let order2 = family
            .flex_family_direction_row_terms(0, &states, first, second, None)
            .expect("Dual2<Jet2> family row");
        let direction =
            Array1::from_iter((0..slices.total).map(|axis| -0.035 + 0.007 * (axis % 9) as f64));
        let order3 = family
            .flex_family_direction_row_terms(0, &states, first, second, Some(&direction))
            .expect("Dual2<Jet3> family row");
        let assert_same = |left: &FlexFamilyCoefficientTerms,
                           right: &FlexFamilyCoefficientTerms,
                           channel: &str| {
            assert_eq!(
                left.objective.to_bits(),
                right.objective.to_bits(),
                "{channel} V"
            );
            for axis in 0..slices.total {
                assert_eq!(
                    left.gradient[axis].to_bits(),
                    right.gradient[axis].to_bits(),
                    "{channel} g[{axis}]"
                );
                for other in 0..slices.total {
                    assert_eq!(
                        left.hessian[[axis, other]].to_bits(),
                        right.hessian[[axis, other]].to_bits(),
                        "{channel} H[{axis},{other}]"
                    );
                }
            }
        };
        assert_same(&order2.first, &order3.first, "first");
        assert_same(&order2.second, &order3.second, "second");
        let drift = order3.directional.expect("nonzero Jet3 beta drift");
        let expected_value = order2.first.gradient.dot(&direction);
        let tolerance =
            |actual: f64, expected: f64| 1.0e-10 * (1.0 + actual.abs().max(expected.abs()));
        assert!(
            (drift.objective - expected_value).abs() <= tolerance(drift.objective, expected_value),
            "family beta drift V {} != g·d {}",
            drift.objective,
            expected_value,
        );
        for axis in 0..slices.total {
            let expected_gradient = order2.first.hessian.row(axis).dot(&direction);
            assert!(
                (drift.gradient[axis] - expected_gradient).abs()
                    <= tolerance(drift.gradient[axis], expected_gradient),
                "family beta drift g[{axis}] {} != H[row]·d {}",
                drift.gradient[axis],
                expected_gradient,
            );
        }
        assert!(drift.hessian.iter().all(|value| value.is_finite()));
        assert!(drift.hessian.iter().any(|value| *value != 0.0));

        // A design direction is not a beta direction: its epsilon seed owns
        // both X_psi beta and X_psi.  With the fixture's scalar marginal
        // design this gives two independent analytic identities, including
        // the pullback-map contribution to the marginal score.
        let x = family.marginal_design.to_dense()[[0, 0]];
        let x_psi = 0.17;
        let beta = states[1].beta[0];
        let design = family
            .flex_family_design_direction_row_terms(
                0,
                &states,
                first,
                second,
                1,
                &Array1::from(vec![x_psi]),
            )
            .expect("Dual2<Jet3> family-by-design row");
        assert_same(&order2.first, &design.first, "design first base");
        assert_same(&order2.second, &design.second, "design second base");
        let design_drift = design.directional.expect("nonzero design drift");
        let marginal_axis = slices.marginal.start;
        let h_psi = x_psi * beta;
        let expected_design_objective = order2.first.gradient[marginal_axis] * h_psi / x;
        assert!(
            (design_drift.objective - expected_design_objective).abs()
                <= tolerance(design_drift.objective, expected_design_objective),
            "family-by-design objective {} != analytic {}",
            design_drift.objective,
            expected_design_objective,
        );
        let expected_design_score = x_psi * order2.first.gradient[marginal_axis] / x
            + h_psi * order2.first.hessian[[marginal_axis, marginal_axis]] / x;
        assert!(
            (design_drift.gradient[marginal_axis] - expected_design_score).abs()
                <= tolerance(design_drift.gradient[marginal_axis], expected_design_score,),
            "family-by-design marginal score {} != analytic pullback {}",
            design_drift.gradient[marginal_axis],
            expected_design_score,
        );
        assert!(design_drift.hessian.iter().all(|value| value.is_finite()));
        assert!(design_drift.hessian.iter().any(|value| *value != 0.0));
    }

}
