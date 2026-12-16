//! Exact likelihood derivatives of orders three to six of one rigid row.
//!
//! In its primaries a row's negative log-likelihood is
//!
//! ```text
//!     w₀·log Φ(−η₀) − w(1 − d)·log Φ(−η₁) + w·d·(η₁²/2 − log η′₁),
//! ```
//!
//! and each term reads only a few of them: `η₀` the entry pair `(q₀, g₀)`, `η₁`
//! the exit pair `(q₁, g₁)`. So all derivatives of one total order form a short
//! list ([`RowDerivative`]), and contracting that list with a direction is the
//! same list one order lower. Every directional, traced and all-axes object of
//! the outer calculus is a chain of such contractions of one list, formed once
//! per row by composing Taylor polynomials.

use super::*;

/// The highest total order [`rigid_row_derivative`] forms.
const MAX_ORDER: usize = 6;

/// Derivatives `∂_q^m ∂_g^(K−m)`, `m = 0..=K`, of a function of one location
/// primary and one slope primary, at any order `K` the row reaches.
type PairDerivative = [f64; MAX_ORDER + 1];

const FACTORIAL: [f64; MAX_ORDER + 1] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0];

/// Every derivative of one total order of a rigid row in its `P` primaries.
pub(crate) trait RowDerivative<const P: usize>: Copy + Send + Sync {
    fn zero(order: usize) -> Self;

    /// The derivative taken `counts[axis]` times along each primary `axis`,
    /// with `counts` summing to the order.
    fn entry(&self, counts: [usize; P]) -> f64;

    /// `Σ_a T[a, …]·direction[a]`, one order lower.
    fn contract(&self, direction: &[f64; P]) -> Self;

    /// `Σ_ab weight[a][b]·T[a, b, …]`, two orders lower.
    fn trace(&self, weight: &[[f64; P]; P]) -> Self;

    /// `self += scale·other`, both of one order.
    fn add_scaled(&mut self, scale: f64, other: &Self);

    /// An order-two list as a matrix.
    fn matrix(&self) -> [[f64; P]; P] {
        std::array::from_fn(|a| std::array::from_fn(|b| self.entry(axis_counts([a, b]))))
    }

    /// An order-three list as a tensor.
    fn tensor(&self) -> [[[f64; P]; P]; P] {
        std::array::from_fn(|a| {
            std::array::from_fn(|b| std::array::from_fn(|c| self.entry(axis_counts([a, b, c]))))
        })
    }
}

fn axis_counts<const P: usize, const ORDER: usize>(axes: [usize; ORDER]) -> [usize; P] {
    let mut counts = [0; P];
    for axis in axes {
        counts[axis] += 1;
    }
    counts
}

/// [`RowDerivative::contract`] of a [`PairDerivative`] of order `order`.
fn contract_pair(pair: &PairDerivative, order: usize, q: f64, g: f64) -> PairDerivative {
    let mut out = [0.0; MAX_ORDER + 1];
    for m in 0..order {
        out[m] = q * pair[m + 1] + g * pair[m];
    }
    out
}

/// [`RowDerivative::trace`] of a [`PairDerivative`] on the primaries `(q, g)`.
fn trace_pair<const P: usize>(
    pair: &PairDerivative,
    order: usize,
    weight: &[[f64; P]; P],
    q: usize,
    g: usize,
) -> PairDerivative {
    let mut out = [0.0; MAX_ORDER + 1];
    for m in 0..=order - 2 {
        out[m] = weight[q][q] * pair[m + 2]
            + (weight[q][g] + weight[g][q]) * pair[m + 1]
            + weight[g][g] * pair[m];
    }
    out
}

/// A row on a time-constant slope: the entry and exit terms share the slope
/// primary, and `log η′₁` splits into a function of `(q₁, g)` and `log q̇₁`.
#[derive(Clone, Copy)]
pub(crate) struct TimeConstantDerivative {
    order: usize,
    entry: PairDerivative,
    pub(super) exit: PairDerivative,
    /// The pure `q̇₁` derivative.
    rate: f64,
}

impl RowDerivative<STATIC_SLOPE_PRIMARIES> for TimeConstantDerivative {
    fn zero(order: usize) -> Self {
        Self { order, entry: [0.0; MAX_ORDER + 1], exit: [0.0; MAX_ORDER + 1], rate: 0.0 }
    }

    fn entry(&self, [q0, q1, qd1, _]: [usize; STATIC_SLOPE_PRIMARIES]) -> f64 {
        match (q0, q1, qd1) {
            (0, 0, 0) => self.entry[0] + self.exit[0],
            (_, 0, 0) => self.entry[q0],
            (0, _, 0) => self.exit[q1],
            (0, 0, _) if qd1 == self.order => self.rate,
            _ => 0.0,
        }
    }

    fn contract(&self, direction: &[f64; STATIC_SLOPE_PRIMARIES]) -> Self {
        let g = direction[PRIMARY_SLOPE];
        Self {
            order: self.order - 1,
            entry: contract_pair(&self.entry, self.order, direction[PRIMARY_Q0], g),
            exit: contract_pair(&self.exit, self.order, direction[PRIMARY_Q1], g),
            rate: self.rate * direction[PRIMARY_QD1],
        }
    }

    fn trace(&self, weight: &[[f64; STATIC_SLOPE_PRIMARIES]; STATIC_SLOPE_PRIMARIES]) -> Self {
        Self {
            order: self.order - 2,
            entry: trace_pair(&self.entry, self.order, weight, PRIMARY_Q0, PRIMARY_SLOPE),
            exit: trace_pair(&self.exit, self.order, weight, PRIMARY_Q1, PRIMARY_SLOPE),
            rate: self.rate * weight[PRIMARY_QD1][PRIMARY_QD1],
        }
    }

    fn add_scaled(&mut self, scale: f64, other: &Self) {
        for m in 0..=self.order {
            self.entry[m] += scale * other.entry[m];
            self.exit[m] += scale * other.exit[m];
        }
        self.rate += scale * other.rate;
    }
}

/// Derivatives of order [`MAX_ORDER`] in the four exit primaries.
const EXIT_DERIVATIVES: usize = exit_rank(0, 0, MAX_ORDER) + 1;

/// Exit primaries of the follow-up frame, `q₁` first.
const EXIT_AXES: [usize; 4] = [PRIMARY_Q1, PRIMARY_QD1, PRIMARY_SLOPE_EXIT, PRIMARY_SLOPE_RATE];

/// The position of `∂_q̇₁^qd ∂_g₁^g ∂_ġ₁^gd ∂_q₁^rest` among the derivatives of
/// one total order. The power of `q₁` is what the order leaves over, so the
/// position does not name the order.
const fn exit_rank(qd: usize, g: usize, gd: usize) -> usize {
    let (first, second) = (qd + g + gd, g + gd);
    first * (first + 1) * (first + 2) / 6 + second * (second + 1) / 2 + gd
}

/// The powers `(qd, g, gd)` of [`exit_rank`] up to total `order`, in rank order.
fn exit_powers(order: usize) -> impl Iterator<Item = [usize; 3]> {
    (0..=order).flat_map(|first| {
        (0..=first)
            .flat_map(move |second| (0..=second).map(move |gd| [first - second, second - gd, gd]))
    })
}

/// A row on a follow-up-varying slope: the entry term has its own slope
/// primary, and `log η′₁` couples all four exit primaries.
#[derive(Clone, Copy)]
pub(crate) struct FollowUpDerivative {
    order: usize,
    entry: PairDerivative,
    exit: [f64; EXIT_DERIVATIVES],
}

impl FollowUpDerivative {
    /// The exit derivative at `powers` taken once more along each of `axes`,
    /// indices into [`EXIT_AXES`].
    fn raised<const RAISE: usize>(&self, [qd, g, gd]: [usize; 3], axes: [usize; RAISE]) -> f64 {
        let mut powers = [0, qd, g, gd];
        for axis in axes {
            powers[axis] += 1;
        }
        self.exit[exit_rank(powers[1], powers[2], powers[3])]
    }
}

impl RowDerivative<DYNAMIC_SLOPE_PRIMARIES> for FollowUpDerivative {
    fn zero(order: usize) -> Self {
        Self { order, entry: [0.0; MAX_ORDER + 1], exit: [0.0; EXIT_DERIVATIVES] }
    }

    fn entry(&self, [q0, _, qd1, g0, g1, gd1]: [usize; DYNAMIC_SLOPE_PRIMARIES]) -> f64 {
        if q0 + g0 == self.order {
            self.entry[q0]
        } else if q0 + g0 == 0 {
            self.exit[exit_rank(qd1, g1, gd1)]
        } else {
            0.0
        }
    }

    fn contract(&self, direction: &[f64; DYNAMIC_SLOPE_PRIMARIES]) -> Self {
        let mut exit = [0.0; EXIT_DERIVATIVES];
        for (value, powers) in exit.iter_mut().zip(exit_powers(self.order - 1)) {
            for (axis, &primary) in EXIT_AXES.iter().enumerate() {
                *value += direction[primary] * self.raised(powers, [axis]);
            }
        }
        let (q, g) = (direction[PRIMARY_Q0], direction[PRIMARY_SLOPE]);
        Self { order: self.order - 1, entry: contract_pair(&self.entry, self.order, q, g), exit }
    }

    fn trace(&self, weight: &[[f64; DYNAMIC_SLOPE_PRIMARIES]; DYNAMIC_SLOPE_PRIMARIES]) -> Self {
        let mut exit = [0.0; EXIT_DERIVATIVES];
        for (value, powers) in exit.iter_mut().zip(exit_powers(self.order - 2)) {
            for (a, &left) in EXIT_AXES.iter().enumerate() {
                for (b, &right) in EXIT_AXES.iter().enumerate() {
                    *value += weight[left][right] * self.raised(powers, [a, b]);
                }
            }
        }
        let entry = trace_pair(&self.entry, self.order, weight, PRIMARY_Q0, PRIMARY_SLOPE);
        Self { order: self.order - 2, entry, exit }
    }

    fn add_scaled(&mut self, scale: f64, other: &Self) {
        for m in 0..=self.order {
            self.entry[m] += scale * other.entry[m];
        }
        for (value, term) in self.exit.iter_mut().zip(&other.exit) {
            *value += scale * term;
        }
    }
}

/// Every derivative of total order `order` (three to six) of the rigid row's
/// negative log-likelihood at `primaries`, on the row the value path admits.
///
/// Out of line, so that a Rayon split frame of a caller does not hold the row
/// program (gam#2967).
#[inline(never)]
pub(crate) fn rigid_row_derivative<const P: usize, G: SlopeRowGeometry<P>>(
    order: usize,
    primaries: &[f64; P],
    inputs: &RigidRowInputs,
) -> Result<G::Derivative, String> {
    if inputs.wi == 0.0 {
        return Ok(G::Derivative::zero(order));
    }
    let [neg_eta0, neg_eta1, rate] = rigid_row_admission_witnesses::<P, G>(primaries, inputs);
    validate_rigid_row_admission::<P, G>(primaries[PRIMARY_QD1], inputs, neg_eta0, neg_eta1, rate)?;
    let neg_etas = [neg_eta0, neg_eta1];
    match order {
        3 => G::row_derivative::<4>(primaries, inputs, neg_etas),
        4 => G::row_derivative::<5>(primaries, inputs, neg_etas),
        5 => G::row_derivative::<6>(primaries, inputs, neg_etas),
        6 => G::row_derivative::<7>(primaries, inputs, neg_etas),
        _ => Err(format!("a rigid row has no likelihood derivative list of order {order}")),
    }
}

impl SurvivalMarginalSlopeFamily {
    /// [`rigid_row_derivative`] of row `row` at the coefficients of `block_states`.
    pub(crate) fn row_derivative<const P: usize, G: SlopeRowGeometry<P>>(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        order: usize,
    ) -> Result<G::Derivative, String> {
        let context = "survival marginal-slope row derivatives";
        let inputs = rigid_row_inputs(self, block_states, row, context)?;
        let primaries = rigid_row_kernel_primaries::<P, G>(self, block_states, row)?;
        rigid_row_derivative::<P, G>(order, &primaries, &inputs)
    }
}

/// The primary direction along one axis.
pub(super) fn unit_direction<const P: usize>(axis: usize) -> [f64; P] {
    let mut direction = [0.0; P];
    direction[axis] = 1.0;
    direction
}

/// A primary direction in the frame of width `P`.
pub(super) fn primary_direction<const P: usize>(
    direction: ArrayView1<'_, f64>,
) -> Result<[f64; P], String> {
    if direction.len() != P {
        return Err(format!(
            "survival marginal-slope row: a primary direction has {} entries, expected {P}",
            direction.len()
        ));
    }
    Ok(std::array::from_fn(|axis| direction[axis]))
}

pub(super) fn primary_matrix<const P: usize>(matrix: [[f64; P]; P]) -> Array2<f64> {
    Array2::from_shape_fn((P, P), |(a, b)| matrix[a][b])
}

/// A Taylor polynomial in `(δq, δg)`, one location primary and one slope
/// primary: `[i][k]` multiplies `δq^i·δg^k`, through total degree `N − 1`.
type Taylor<const N: usize> = [[f64; N]; N];

/// The product of two polynomials through total degree `degree`.
fn taylor_product<const N: usize>(a: &Taylor<N>, b: &Taylor<N>, degree: usize) -> Taylor<N> {
    let mut out = [[0.0; N]; N];
    for i in 0..=degree {
        for k in 0..=degree - i {
            for i2 in 0..=degree - i - k {
                for k2 in 0..=degree - i - k - i2 {
                    out[i + i2][k + k2] += a[i][k] * b[i2][k2];
                }
            }
        }
    }
    out
}

/// The order-`N − 1` derivatives of `F(x(q, g))`: `leaf` is `F`'s derivative
/// stack at the point and `inner` the expansion of `x` there, whose constant
/// term is not read.
fn composed_derivative<const N: usize>(leaf: &[f64; N], inner: &Taylor<N>) -> PairDerivative {
    let order = N - 1;
    let mut motion = *inner;
    motion[0][0] = 0.0;
    let mut value = [[0.0; N]; N];
    value[0][0] = leaf[order] / FACTORIAL[order];
    for n in (0..order).rev() {
        // `n` more factors of the motion follow, each of degree one or more.
        value = taylor_product(&value, &motion, order - n);
        value[0][0] += leaf[n] / FACTORIAL[n];
    }
    let mut out = [0.0; MAX_ORDER + 1];
    for m in 0..=order {
        out[m] = value[m][order - m] * FACTORIAL[m] * FACTORIAL[order - m];
    }
    out
}

/// The derivative stack of `scale·log Φ(−η)` in `η`, at `−η = neg_eta`.
fn survival_leaf<const N: usize>(neg_eta: f64, scale: f64) -> [f64; N] {
    let mut leaf = [0.0; N];
    // A term the row does not carry may have a non-finite margin.
    if scale != 0.0 {
        let through_fourth;
        let through_sixth;
        let stack: &[f64] = if N <= 5 {
            through_fourth = gam_math::probability::normal_logcdf_derivatives(neg_eta);
            &through_fourth
        } else {
            through_sixth = gam_math::probability::normal_logcdf_derivatives_through_sixth(neg_eta);
            &through_sixth
        };
        for (n, value) in leaf.iter_mut().enumerate() {
            *value = if n % 2 == 0 { scale * stack[n] } else { -scale * stack[n] };
        }
    }
    leaf
}

/// The derivative stack of the exit terms in `η₁`: the censored survival factor
/// and the event's normal density.
fn exit_leaf<const N: usize>(neg_eta: f64, inputs: &RigidRowInputs) -> [f64; N] {
    let event = inputs.wi * inputs.di;
    let mut leaf = survival_leaf(neg_eta, -inputs.wi * (1.0 - inputs.di));
    leaf[1] -= event * neg_eta;
    leaf[2] += event;
    leaf
}

/// `d^n/dx^n (scale·log x)` for `n ≥ 1`; the value is not read by a derivative.
fn log_derivative(scale: f64, x: f64, n: usize) -> f64 {
    let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
    sign * scale * FACTORIAL[n - 1] / x.powi(n as i32)
}

/// The two channels one follow-up endpoint feeds the row: the index `η` and the
/// factor `∂η/∂q`, expanded in `(δq, δg)`.
struct Endpoint<const N: usize> {
    index: Taylor<N>,
    rate: Taylor<N>,
}

/// Taylor coefficients of `c(g + δg)`, `c² = 1 + s²V·g²`, one order past the
/// row's so that `c′` reaches it too.
fn scale_coefficients(g: f64, inputs: &RigidRowInputs) -> [f64; MAX_ORDER + 2] {
    let a = inputs.probit_scale.powi(2) * inputs.covariance_ones;
    let mut c = [0.0; MAX_ORDER + 2];
    c[0] = (1.0 + a * g * g).sqrt();
    for n in 1..c.len() {
        let square = match n {
            1 => 2.0 * a * g,
            2 => a,
            _ => 0.0,
        };
        c[n] = (square - (1..n).map(|j| c[j] * c[n - j]).sum::<f64>()) / (2.0 * c[0]);
    }
    c
}

/// The closed form on a standard-normal law, `η = q·c(g) + s·z·g`.
fn closed_form_endpoint<const N: usize>(q: f64, g: f64, inputs: &RigidRowInputs) -> Endpoint<N> {
    let c = scale_coefficients(g, inputs);
    let mut endpoint = Endpoint { index: [[0.0; N]; N], rate: [[0.0; N]; N] };
    for k in 0..N {
        endpoint.index[0][k] = q * c[k];
        endpoint.rate[0][k] = c[k];
        if k + 1 < N {
            endpoint.index[1][k] = c[k];
        }
    }
    endpoint.index[0][1] += inputs.probit_scale * inputs.z_sum;
    endpoint
}

/// The index `η = α(q, b) + b·z`, `b = s·g`, on a declared latent law, from the
/// anchor's Taylor table in `(δq, δb)`.
fn anchored_index<const N: usize, const SLOTS: usize>(
    table: &[[f64; SLOTS]; SLOTS],
    inputs: &RigidRowInputs,
) -> Taylor<N> {
    let mut index = [[0.0; N]; N];
    for i in 0..N {
        for k in 0..N - i {
            index[i][k] = table[i][k] * inputs.probit_scale.powi(k as i32);
        }
    }
    index[0][1] += inputs.probit_scale * inputs.z_sum;
    index
}

/// `∂_q α(q, b)` from the same table, one order higher in `q`.
fn anchored_rate<const N: usize, const SLOTS: usize>(
    table: &[[f64; SLOTS]; SLOTS],
    inputs: &RigidRowInputs,
) -> Taylor<N> {
    let mut rate = [[0.0; N]; N];
    for i in 0..N {
        for k in 0..N - i {
            rate[i][k] = (i + 1) as f64 * table[i + 1][k] * inputs.probit_scale.powi(k as i32);
        }
    }
    rate
}

/// The derivatives of a time-constant row from its two expanded endpoints.
fn time_constant_derivative<const N: usize>(
    primaries: &[f64; STATIC_SLOPE_PRIMARIES],
    inputs: &RigidRowInputs,
    [neg_eta0, neg_eta1]: [f64; 2],
    entry: &Taylor<N>,
    exit: &Endpoint<N>,
) -> TimeConstantDerivative {
    let order = N - 1;
    let mut out = TimeConstantDerivative::zero(order);
    if inputs.wi_entry != 0.0 {
        out.entry = composed_derivative(&survival_leaf(neg_eta0, inputs.wi_entry), entry);
    }
    out.exit = composed_derivative(&exit_leaf(neg_eta1, inputs), &exit.index);
    let event = inputs.wi * inputs.di;
    if event != 0.0 {
        let leaf: [f64; N] = std::array::from_fn(|n| {
            if n == 0 { 0.0 } else { log_derivative(-event, exit.rate[0][0], n) }
        });
        let log_rate = composed_derivative(&leaf, &exit.rate);
        for (value, term) in out.exit.iter_mut().zip(log_rate) {
            *value += term;
        }
        out.rate = log_derivative(-event, primaries[PRIMARY_QD1], order);
    }
    out
}

/// [`SlopeRowGeometry::row_derivative`] of the closed-form time-constant frame.
pub(super) fn static_row_derivative<const N: usize>(
    primaries: &[f64; STATIC_SLOPE_PRIMARIES],
    inputs: &RigidRowInputs,
    neg_etas: [f64; 2],
) -> TimeConstantDerivative {
    let g = primaries[PRIMARY_SLOPE];
    let entry = closed_form_endpoint::<N>(primaries[PRIMARY_Q0], g, inputs);
    let exit = closed_form_endpoint(primaries[PRIMARY_Q1], g, inputs);
    time_constant_derivative(primaries, inputs, neg_etas, &entry.index, &exit)
}

/// [`SlopeRowGeometry::row_derivative`] of the anchored frame. Orders through
/// four read the tables the row's root slots hold; an event row's order five
/// reads `log ∂_qα` through order five, which is `α` through order six, solved
/// on demand at the slot's root (gam#2945).
pub(super) fn anchored_row_derivative<const N: usize>(
    primaries: &[f64; STATIC_SLOPE_PRIMARIES],
    inputs: &RigidRowInputs,
    neg_etas: [f64; 2],
) -> Result<TimeConstantDerivative, String> {
    let row = inputs.row;
    if N > ANCHOR_SIXTH_SLOTS - 1 {
        return Err(format!(
            "survival marginal-slope row {row}: a declared latent law has likelihood derivatives \
             through order five"
        ));
    }
    let context = inputs.anchor.ok_or_else(|| {
        format!("survival marginal-slope row {row}: the anchored frame has no declared latent law")
    })?;
    let slope = inputs.probit_scale * primaries[PRIMARY_SLOPE];
    let table = |q: f64, kind: SurvivalInterceptSlotKind| {
        anchor_taylor_in_slot(q, slope, context, row, survival_anchor_slot(kind))
    };
    let entry = if inputs.wi_entry == 0.0 {
        [[0.0; N]; N]
    } else {
        let table = table(primaries[PRIMARY_Q0], SurvivalInterceptSlotKind::Entry)?;
        anchored_index(table.coefficients(), inputs)
    };
    let q1 = primaries[PRIMARY_Q1];
    let table = table(q1, SurvivalInterceptSlotKind::Exit)?;
    let coefficients = table.coefficients();
    let rate = if inputs.di == 0.0 {
        [[0.0; N]; N]
    } else if N < coefficients.len() {
        anchored_rate(coefficients, inputs)
    } else {
        let sixth = anchor_taylor_through_sixth(coefficients[0][0], q1, slope, context.grid)?;
        anchored_rate(&sixth, inputs)
    };
    let exit = Endpoint { index: anchored_index(coefficients, inputs), rate };
    Ok(time_constant_derivative(primaries, inputs, neg_etas, &entry, &exit))
}

/// [`SlopeRowGeometry::row_derivative`] of the follow-up frame.
pub(super) fn follow_up_row_derivative<const N: usize>(
    primaries: &[f64; DYNAMIC_SLOPE_PRIMARIES],
    inputs: &RigidRowInputs,
    [neg_eta0, neg_eta1]: [f64; 2],
) -> FollowUpDerivative {
    let order = N - 1;
    let mut out = FollowUpDerivative::zero(order);
    if inputs.wi_entry != 0.0 {
        let entry =
            closed_form_endpoint::<N>(primaries[PRIMARY_Q0], primaries[PRIMARY_SLOPE], inputs);
        out.entry = composed_derivative(&survival_leaf(neg_eta0, inputs.wi_entry), &entry.index);
    }
    let exit =
        closed_form_endpoint::<N>(primaries[PRIMARY_Q1], primaries[PRIMARY_SLOPE_EXIT], inputs);
    let pair = composed_derivative(&exit_leaf(neg_eta1, inputs), &exit.index);
    for (m, value) in pair.iter().take(N).enumerate() {
        out.exit[exit_rank(0, order - m, 0)] = *value;
    }
    let event = inputs.wi * inputs.di;
    if event != 0.0 {
        add_log_index_rate(primaries, inputs, order, -event, &mut out.exit);
    }
    out
}

/// Add the order-`order` derivatives of `scale·log η′₁`, with
/// `η′₁ = c(g₁)·q̇₁ + (q₁·c′(g₁) + s·z)·ġ₁`.
///
/// `Λ = log L` has the Taylor coefficients `|m|·Λ_m·L_0 = |m|·L_m −
/// Σ_{0<e<m} |m − e|·Λ_{m−e}·L_e`, which is Euler's identity `L·EΛ = EL` for the
/// degree operator `E`. `L` has five families of terms, one per product of the
/// other three primaries it contains, each a series in `δg₁`.
fn add_log_index_rate(
    primaries: &[f64; DYNAMIC_SLOPE_PRIMARIES],
    inputs: &RigidRowInputs,
    order: usize,
    scale: f64,
    exit: &mut [f64; EXIT_DERIVATIVES],
) {
    let [_, q1, qd1, _, g1, gd1] = *primaries;
    let c = scale_coefficients(g1, inputs);
    let c_prime = |k: usize| (k + 1) as f64 * c[k + 1];
    let score = |k: usize| {
        q1 * c_prime(k) + if k == 0 { inputs.probit_scale * inputs.z_sum } else { 0.0 }
    };
    let series = |term: &dyn Fn(usize) -> f64| -> [f64; MAX_ORDER + 1] {
        std::array::from_fn(term)
    };
    // `(powers of q₁, q̇₁, ġ₁; coefficients of δg₁^k)`.
    let terms = [
        ([0, 0, 0], series(&|k| qd1 * c[k] + gd1 * score(k))),
        ([1, 0, 0], series(&|k| gd1 * c_prime(k))),
        ([0, 1, 0], series(&|k| c[k])),
        ([0, 0, 1], series(&score)),
        ([1, 0, 1], series(&c_prime)),
    ];
    let value = terms[0].1[0];
    // Homogeneous parts of `Λ` by degree, each in `exit_rank` order.
    let mut log = [[0.0; EXIT_DERIVATIVES]; MAX_ORDER + 1];
    for degree in 1..=order {
        for [qd, g, gd] in exit_powers(degree) {
            let q = degree - qd - g - gd;
            let mut sum = 0.0;
            for ([term_q, term_qd, term_gd], coefficients) in &terms {
                if *term_q > q || *term_qd > qd || *term_gd > gd {
                    continue;
                }
                for k in 0..=g {
                    let lower = degree - term_q - term_qd - term_gd - k;
                    if lower == 0 {
                        sum += degree as f64 * coefficients[k];
                    } else if lower < degree {
                        let rank = exit_rank(qd - term_qd, g - k, gd - term_gd);
                        sum -= lower as f64 * log[lower][rank] * coefficients[k];
                    }
                }
            }
            log[degree][exit_rank(qd, g, gd)] = sum / (degree as f64 * value);
        }
    }
    for [qd, g, gd] in exit_powers(order) {
        let rank = exit_rank(qd, g, gd);
        let q = order - qd - g - gd;
        exit[rank] += scale
            * log[order][rank]
            * FACTORIAL[q]
            * FACTORIAL[qd]
            * FACTORIAL[g]
            * FACTORIAL[gd];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::skewed_grid;
    use gam_math::jet_scalar::JetScalar;
    use gam_math::jet_tower::Tower4;

    fn inputs<'a>(event: f64, wi_entry: f64, anchor: Option<AnchorRowContext<'a>>) -> RigidRowInputs<'a> {
        RigidRowInputs {
            row: 0,
            wi: 1.7,
            wi_entry,
            di: event,
            z_sum: 0.7,
            covariance_ones: 1.2,
            probit_scale: 0.9,
            qd1_lower: 1e-8,
            anchor,
        }
    }

    /// Every index tuple of `order` axes, as how often it takes each axis.
    fn index_counts<const P: usize>(order: usize) -> impl Iterator<Item = [usize; P]> {
        (0..P.pow(order as u32)).map(move |code| {
            let mut counts = [0; P];
            (0..order).fold(code, |rest, _| {
                counts[rest % P] += 1;
                rest / P
            });
            counts
        })
    }

    /// The direct second-order lowering and the lists of orders three and four
    /// are the row program's own dense tower, and each list is the central
    /// difference of the order below it.
    fn check_frame<const P: usize, G: SlopeRowGeometry<P>>(
        point: [f64; P],
        inputs: &RigidRowInputs,
        highest: usize,
    ) {
        let label = format!("{} event={} entry={} at {point:?}", G::NAME, inputs.di, inputs.wi_entry);
        let close = |got: f64, want: f64, tolerance: f64, what: &str| {
            assert!(
                (got - want).abs() <= tolerance * (1.0 + want.abs()),
                "{label}: {what} {got:e}, expected {want:e}"
            );
        };
        let order2 = |at: &[f64; P]| rigid_row_order2::<P, G>(at, inputs).expect("second order");
        let list = |order: usize, at: &[f64; P]| {
            rigid_row_derivative::<P, G>(order, at, inputs).unwrap_or_else(|e| panic!("{label}: {e}"))
        };

        let vars: [Tower4<P>; P] = std::array::from_fn(|axis| Tower4::variable(point[axis], axis));
        let tower = rigid_row_nll::<P, G, _>(&vars, inputs).expect("dense tower");
        let (value, gradient, hessian) = order2(&point);
        close(value, tower.v, 1e-12, "value");
        let third = list(3, &point).tensor();
        for a in 0..P {
            close(gradient[a], tower.g[a], 1e-9, "gradient");
            let fourth = list(4, &point).contract(&unit_direction(a)).tensor();
            for b in 0..P {
                close(hessian[a][b], tower.h[a][b], 1e-8, "Hessian");
                for c in 0..P {
                    close(third[a][b][c], tower.t3[a][b][c], 1e-9, "third derivative");
                    for d in 0..P {
                        close(fourth[b][c][d], tower.t4[a][b][c][d], 1e-9, "fourth derivative");
                    }
                }
            }
        }

        let step = 1e-5;
        for order in 3..=highest {
            for axis in 0..P {
                let lower = |sign: f64| -> Vec<f64> {
                    let mut at = point;
                    at[axis] += sign * step;
                    if order == 3 {
                        return order2(&at).2.into_iter().flatten().collect();
                    }
                    let list = list(order - 1, &at);
                    index_counts(order - 1).map(|counts| list.entry(counts)).collect()
                };
                let exact = list(order, &point).contract(&unit_direction(axis));
                for ((up, down), counts) in
                    lower(1.0).iter().zip(lower(-1.0)).zip(index_counts(order - 1))
                {
                    let what = format!("order {order} {counts:?} along {axis}");
                    close(exact.entry(counts), (up - down) / (2.0 * step), 3e-6, &what);
                }
            }
        }

        // A trace is the contraction over every pair of axes.
        let weight: [[f64; P]; P] =
            std::array::from_fn(|a| std::array::from_fn(|b| 0.3 * (a + b) as f64 - 0.2 * (a * b) as f64));
        let fifth = list(5, &point);
        let mut by_axes = G::Derivative::zero(3);
        for a in 0..P {
            for b in 0..P {
                by_axes.add_scaled(weight[a][b], &fifth.contract(&unit_direction(a)).contract(&unit_direction(b)));
            }
        }
        let (traced, by_axes) = (fifth.trace(&weight).tensor(), by_axes.tensor());
        for (got, want) in traced.iter().flatten().flatten().zip(by_axes.iter().flatten().flatten()) {
            assert!((got - want).abs() <= 1e-11 * (1.0 + want.abs()), "{label}: trace {got:e} vs {want:e}");
        }
        if inputs.wi_entry == 0.0 {
            // A row entering at the time origin has no entry factor (gnomon#2336).
            let mut entry_moved = point;
            entry_moved[PRIMARY_Q0] += 2.5;
            let moved = list(5, &entry_moved).contract(&point).contract(&point).tensor();
            assert_eq!(moved, fifth.contract(&point).contract(&point).tensor(), "{label}: reads the entry index");
        }
    }

    #[test]
    fn row_derivatives_match_the_dense_tower_and_differences_in_every_frame() {
        let grid = skewed_grid();
        let law = AnchorRowContext { grid: grid.view(), roots: None };
        for event in [0.0, 1.0] {
            for wi_entry in [0.0, 1.7] {
                for slope in [-1.3, 0.0, 0.8] {
                    let point = [-0.9, 0.4, 1.1, slope];
                    let row = inputs(event, wi_entry, None);
                    check_frame::<4, StaticSlopeGeometry>(point, &row, 6);
                    let row = inputs(event, wi_entry, Some(law));
                    check_frame::<4, AnchoredStaticSlopeGeometry>(point, &row, 5);
                }
                for rate in [-0.3, 0.0, 0.4] {
                    let row = inputs(event, wi_entry, None);
                    check_frame::<6, DynamicSlopeGeometry>([-0.9, 0.4, 1.1, -0.7, 0.8, rate], &row, 6);
                }
            }
        }
    }
}
