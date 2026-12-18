//! The penalties of a Matérn smooth and their derivatives in its length scales.
//!
//! A Matérn kernel of smoothness `ν = n + 1/2` is `φ(r) = e^{−a}·θ_n(a)/θ_n(0)` with `a = s·r`,
//! `s = √(2ν)/ℓ` and the reverse Bessel polynomial `θ_n`. The functions `φ_0 = φ` and
//! `φ_{k+1} = φ_k'(r)/r` stay in this family ([`MaternLadder`]), and everything here is read off
//! them. With the metric `r² = Σ w_a h_a²` and `g_a = w_a h_a`:
//!
//! - A derivative of `φ` along the axes `a, b, c, …` is a sum over the ways to join some of them in
//!   pairs. A pair gives `δ_ab w_a`, a single axis gives `g_a`, and `m` axes with `j` pairs have
//!   the factor `φ_{m−j}`. So the gradient is `φ_1 g_a`, the Hessian `φ_2 g_a g_b + φ_1 δ_ab w_a`.
//! - In `ψ_e`, where the weight of the axis `e` is `w_e = e^{2ψ_e}`, the derivative of `φ_k` is
//!   `φ_{k+1}·w_e h_e²`, and that of a weight is twice the weight.
//! - In `ψ = ln(1/ℓ)` the derivative of `φ_k` is `2k φ_k + r² φ_{k+1}`.

use super::*;

/// `θ_n = (2n − 1)·θ_{n−1} + a²·θ_{n−2}`, by powers of `a`.
const REVERSE_BESSEL: [&[f64]; 5] = [
    &[1.0],
    &[1.0, 1.0],
    &[3.0, 3.0, 1.0],
    &[15.0, 15.0, 6.0, 1.0],
    &[105.0, 105.0, 45.0, 10.0, 1.0],
];

/// The functions `φ_0 = φ`, `φ_{k+1} = φ_k'(r)/r` of a Matérn kernel at one distance, each times
/// `exp(decay)`.
pub(crate) struct MaternLadder {
    n: usize,
    s: f64,
    a: f64,
    /// `exp((decay − a)/2)`. One half is multiplied before the polynomial and one behind it, so a
    /// result is zero only when it is too small for `f64` itself.
    half: f64,
}

impl MaternLadder {
    /// With a `decay` other than zero ([`nearest_decay`]), `r` must be positive.
    pub(crate) fn new(
        r: f64,
        length_scale: f64,
        nu: MaternNu,
        decay: f64,
    ) -> Result<Self, BasisError> {
        validate_matern_inputs(r, length_scale)?;
        let s = (2.0 * nu.half_integer_value()).sqrt() / length_scale;
        let a = s * r;
        let n = nu.half_integer_value() as usize;
        Ok(Self { n, s, a, half: (0.5 * (decay - a)).exp() })
    }

    /// `r^(2k−m)·φ_k`, which is `s^m` times a function of `a` alone. Infinite at `r = 0` where it
    /// has no limit.
    ///
    /// `φ_k = (−s²)^k·e^{−a}·θ_{n−k}(a)/θ_n(0)`, where `θ_{−j}(a) = θ_{j−1}(a)/a^{2j−1}`.
    pub(crate) fn rung(&self, k: usize, m: usize) -> f64 {
        if self.half == 0.0 {
            // The polynomial can be infinite here.
            return 0.0;
        }
        let n = self.n;
        let (theta, power) = if k <= n {
            (REVERSE_BESSEL[n - k], 2 * k as i32 - m as i32)
        } else {
            (REVERSE_BESSEL[k - n - 1], 2 * n as i32 + 1 - m as i32)
        };
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let size = sign * self.s.powi(m as i32) * self.a.powi(power) / REVERSE_BESSEL[n][0];
        let polynomial = theta.iter().rev().fold(0.0_f64, |sum, c| sum * self.a + c);
        size * self.half * polynomial * self.half
    }
}

/// What a kernel derivative is differentiated in: nothing, `ψ = ln(1/ℓ)` once or twice, or the
/// `ψ_e` of one or two axes, where the weight of the axis `e` is `e^{2ψ_e}`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum KernelMove {
    Stay,
    Scale,
    ScaleTwice,
    Axis(usize),
    Axes(usize, usize),
}

/// The derivatives of the kernel in space at one displacement `h` from a center.
pub(crate) struct KernelPair<'a> {
    /// `r^(2k−m)·φ_k` for the order `m` in question, by `k`.
    rungs: [f64; 6],
    weights: &'a [f64],
    /// `w_a h_a/r`, the slope of `r` along each axis.
    slope: SmallVec<[f64; 4]>,
    /// `w_a h_a²/r²`, the share of each axis in `r²`.
    share: SmallVec<[f64; 4]>,
}

impl<'a> KernelPair<'a> {
    pub(crate) fn new(
        ladder: &MaternLadder,
        order: usize,
        r: f64,
        h: &[f64],
        weights: &'a [f64],
    ) -> Self {
        let mut rungs = [0.0; 6];
        for k in order - order / 2..=order + 2 {
            rungs[k] = ladder.rung(k, order);
        }
        // `r²` underflows long before `r` does, so only `h/r` is formed.
        let unit = |h: f64| if r > 0.0 { h / r } else { 0.0 };
        let slope = h.iter().zip(weights).map(|(&h, w)| w * unit(h)).collect();
        let share = h.iter().zip(weights).map(|(&h, w)| w * unit(h) * unit(h)).collect();
        Self { rungs, weights, slope, share }
    }

    /// The derivative of the kernel along `axes`, at most three, moved `along`.
    pub(crate) fn entry(&self, axes: &[usize], along: KernelMove) -> f64 {
        let order = axes.len();
        let singles: f64 = axes.iter().map(|&axis| self.slope[axis]).product();
        let mut sum = singles * self.moved(order, axes, along);
        for i in 0..order {
            for j in i + 1..order {
                if axes[i] != axes[j] {
                    continue;
                }
                // The pair has one weight, and so one axis for `ψ_e` to move.
                let mut weighed = SmallVec::<[usize; 3]>::from_slice(axes);
                weighed.remove(j);
                let mut value = self.weights[axes[i]];
                for (position, &axis) in weighed.iter().enumerate() {
                    if position != i {
                        value *= self.slope[axis];
                    }
                }
                sum += value * self.moved(order - 1, &weighed, along);
            }
        }
        sum
    }

    /// `φ_k` of a term with the weights of the axes `weighed`, moved together with these weights.
    fn moved(&self, k: usize, weighed: &[usize], along: KernelMove) -> f64 {
        let (f, share) = (&self.rungs, &self.share);
        let twice = |axis: usize| 2.0 * weighed.iter().filter(|&&w| w == axis).count() as f64;
        match along {
            KernelMove::Stay => f[k],
            KernelMove::Scale => 2.0 * k as f64 * f[k] + f[k + 1],
            KernelMove::ScaleTwice => {
                let power = 2.0 * k as f64;
                power * power * f[k] + 2.0 * (power + 1.0) * f[k + 1] + f[k + 2]
            }
            KernelMove::Axis(e) => twice(e) * f[k] + share[e] * f[k + 1],
            KernelMove::Axes(e, g) => {
                let same = if e == g { 2.0 * share[e] } else { 0.0 };
                twice(e) * twice(g) * f[k]
                    + (twice(e) * share[g] + twice(g) * share[e] + same) * f[k + 1]
                    + share[e] * share[g] * f[k + 2]
            }
        }
    }
}

/// The rows of a symmetric tensor of `order` in `d` axes: every set of axes once, with the square
/// root of the number of its orderings, so that their Gram is the one of the whole tensor.
fn symmetric_rows(order: usize, d: usize) -> Vec<(Vec<usize>, f64)> {
    let mut rows: Vec<(Vec<usize>, f64)> = vec![(Vec::new(), 1.0)];
    for length in 1..=order {
        let mut longer = Vec::new();
        for (axes, orderings) in &rows {
            for axis in axes.last().copied().unwrap_or(0)..d {
                let mut axes: Vec<usize> = axes.clone();
                axes.push(axis);
                let repeats = axes.iter().filter(|&&other| other == axis).count();
                longer.push((axes, orderings * length as f64 / repeats as f64));
            }
        }
        rows = longer;
    }
    rows.into_iter().map(|(axes, orderings)| (axes, orderings.sqrt())).collect()
}

/// The distance between two centers in the metric the collocation operators use.
pub(crate) fn center_distance(
    centers: ArrayView2<'_, f64>,
    k: usize,
    j: usize,
    aniso_log_scales: Option<&[f64]>,
) -> f64 {
    let Some(eta) = aniso_log_scales else {
        return euclidean_distance_rows(centers, k, centers, j);
    };
    let row = |index: usize| {
        let row = centers.row(index).to_slice();
        row.expect("centers is standard-layout, so every row is contiguous")
    };
    aniso_distance_with_scales(row(k), row(j), &aniso_axis_scales(eta))
}

/// `√(2ν)·r/ℓ` at the smallest positive distance `r` between two centers: the exponent that the
/// tension and the third-order operator leave out.
///
/// Neither operator has an entry at a coincidence, so all their entries decay at least like
/// `exp(−√(2ν)·r/ℓ)`. Beyond an exponent of 708 that factor loses digits in `f64`, and beyond 745
/// it is zero, although the penalty `S/‖S‖_F` does not depend on it. The two operators are
/// therefore built without it, at every length scale. Mass and stiffness have an entry of ordinary
/// size at a coincidence and need nothing.
pub(crate) fn nearest_decay(
    centers: ArrayView2<'_, f64>,
    aniso_log_scales: Option<&[f64]>,
    length_scale: f64,
    nu: MaternNu,
) -> f64 {
    let p = centers.nrows();
    let nearest = (0..p)
        .into_par_iter()
        .map(|k| {
            (k + 1..p)
                .map(|j| center_distance(centers, k, j, aniso_log_scales))
                .filter(|&r| r > 0.0)
                .fold(f64::INFINITY, f64::min)
        })
        .reduce(|| f64::INFINITY, f64::min);
    if nearest.is_finite() {
        (2.0 * nu.half_integer_value()).sqrt() / length_scale * nearest
    } else {
        0.0
    }
}

/// The penalty `S = AᵀA` of an operator `D`, for `A = D/√c` with `c = ‖DᵀD‖_F`.
///
/// Its derivatives are taken on `A`, whose own keep `‖S‖_F = 1`: each is the operator's less a
/// part along `A`. So only `D/√c` enters. `c` itself falls like `exp(−2κr)` for a decaying kernel
/// and leaves the range of `f64` long before `D` does ([`operator_chart_scale`]).
pub(crate) struct NormalizedOperator {
    factor: std::sync::Arc<Array2<f64>>,
    penalty: Array2<f64>,
    chart: f64,
    root: f64,
}

/// The first derivative of a [`NormalizedOperator`] along one axis.
pub(crate) struct OperatorSlope {
    factor: std::sync::Arc<Array2<f64>>,
    penalty: Array2<f64>,
    /// Twice the part along `A` that was taken off: `∂ log c`.
    along: f64,
}

impl NormalizedOperator {
    /// `None` for an operator that is zero throughout.
    pub(crate) fn new(operator: &Array2<f64>) -> Option<Self> {
        let chart = operator_chart_scale(operator.iter().copied());
        let charted = operator * chart;
        let (penalty, norm) = normalize_penalty(&fast_ata(&charted));
        if penalty.iter().all(|&entry| entry == 0.0) {
            return None;
        }
        let root = norm.sqrt();
        let factor = std::sync::Arc::new(charted.mapv_into(|entry| entry / root));
        Some(Self { factor, penalty, chart, root })
    }

    fn scaled(&self, operator: Array2<f64>) -> Array2<f64> {
        operator.mapv_into(|entry| entry * self.chart / self.root)
    }

    /// The derivative along an axis, from the operator's.
    ///
    /// With `B = D'/√c`, `A' = B − ½g·A` and `S' = A'ᵀA + AᵀA'`, where `g` makes `⟨S, S'⟩` zero.
    pub(crate) fn slope(&self, operator: Array2<f64>) -> OperatorSlope {
        let mut factor = self.scaled(operator);
        let half = fast_atb(&self.factor, &factor);
        let mut penalty = &half + &half.t();
        let along = (&self.penalty * &penalty).sum();
        penalty.scaled_add(-along, &self.penalty);
        factor.scaled_add(-0.5 * along, &self.factor);
        OperatorSlope { factor: std::sync::Arc::new(factor), penalty, along }
    }

    /// `S'` with the two factors it was formed from.
    pub(crate) fn derivative(&self, slope: &OperatorSlope) -> PenaltyPsiDerivative {
        PenaltyPsiDerivative {
            matrix: slope.penalty.clone(),
            factors: vec![(self.factor.clone(), slope.factor.clone())],
        }
    }

    /// `∂²S` along two axes, which may be the same, from the operator's second derivative.
    ///
    /// The derivative of `A_a = B_a − ½g_a·A` along `b` is `B_ab − ½(g_a·A_b + g_b·A_a) − ½g·A`,
    /// where `g` makes `⟨S, S_ab⟩ + ⟨S_a, S_b⟩` zero.
    pub(crate) fn second(
        &self,
        a: &OperatorSlope,
        b: &OperatorSlope,
        operator: Array2<f64>,
    ) -> PenaltyPsiDerivative {
        let mut factor = self.scaled(operator);
        factor.scaled_add(-0.5 * a.along, &b.factor);
        factor.scaled_add(-0.5 * b.along, &a.factor);
        let half = fast_atb(&self.factor, &factor) + fast_atb(&a.factor, &b.factor);
        let mut penalty = &half + &half.t();
        let along = (&self.penalty * &penalty).sum() + (&a.penalty * &b.penalty).sum();
        penalty.scaled_add(-along, &self.penalty);
        factor.scaled_add(-0.5 * along, &self.factor);
        PenaltyPsiDerivative {
            matrix: penalty,
            factors: vec![
                (self.factor.clone(), std::sync::Arc::new(factor)),
                (a.factor.clone(), b.factor.clone()),
            ],
        }
    }
}

/// The penalty operators of a Matérn smooth: the derivatives of its basis functions at its centers,
/// for every order in [`MaternNu::penalty_orders`].
pub(crate) struct MaternOperators {
    centers: Array2<f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    transform: Option<Array2<f64>>,
    aniso_log_scales: Option<Vec<f64>>,
    weights: Vec<f64>,
    decay: f64,
}

impl MaternOperators {
    pub(crate) fn new(
        centers: ArrayView2<'_, f64>,
        length_scale: f64,
        nu: MaternNu,
        include_intercept: bool,
        transform: Option<&Array2<f64>>,
        aniso_log_scales: Option<&[f64]>,
    ) -> Result<Self, BasisError> {
        let (p, d) = centers.dim();
        if p == 0 || d == 0 {
            crate::bail_invalid_basis!("a Matérn smooth needs at least one covariate and center");
        }
        validate_matern_length_scale(length_scale)?;
        let centers = centers.as_standard_layout().into_owned();
        let decay = nearest_decay(centers.view(), aniso_log_scales, length_scale, nu);
        Ok(Self {
            centers,
            length_scale,
            nu,
            include_intercept,
            transform: transform.cloned(),
            aniso_log_scales: aniso_log_scales.map(<[f64]>::to_vec),
            weights: aniso_log_scales
                .map_or_else(|| vec![1.0; d], centered_aniso_metric_weights),
            decay,
        })
    }

    /// The columns of the smooth: those of the kernel in its chart, and the intercept.
    fn columns(&self) -> usize {
        let kernel = self.transform.as_ref().map_or(self.centers.nrows(), Array2::ncols);
        kernel + usize::from(self.include_intercept)
    }

    /// The exponent that the operator of `order` leaves out ([`nearest_decay`]). An odd order has
    /// no entry at a coincidence.
    pub(crate) fn decay(&self, order: usize) -> f64 {
        if order % 2 == 1 { self.decay } else { 0.0 }
    }

    /// The operator of `order`, up to a rotation of its rows.
    pub(crate) fn value(&self, order: usize) -> Result<Array2<f64>, BasisError> {
        self.rows(order, &[KernelMove::Stay], true)
    }

    /// The operator of `order` differentiated in each of the `moves`, side by side.
    ///
    /// It has `C(d + order − 1, order)` rows a center. With `fold`, the triangle of a QR
    /// factorization stands for the rows once they are many more than the columns: every product of
    /// two sides stays the same.
    fn rows(
        &self,
        order: usize,
        moves: &[KernelMove],
        fold: bool,
    ) -> Result<Array2<f64>, BasisError> {
        let axes = symmetric_rows(order, self.centers.ncols());
        let p = self.centers.nrows();
        let most = if fold { 4 * moves.len() * self.columns() } else { usize::MAX };
        let stack = |held: &[Array2<f64>]| {
            let views: Vec<_> = held.iter().map(|rows| rows.view()).collect();
            ndarray::concatenate(Axis(0), &views).expect("the blocks have the same columns")
        };
        let mut held: Vec<Array2<f64>> = Vec::new();
        let mut count = 0;
        // A block has about as many rows as there are centers, so a pass holds O(p²) numbers.
        let block_centers = p.div_ceil(axes.len());
        for start in (0..p).step_by(block_centers) {
            let centers = start..(start + block_centers).min(p);
            let block = self.block(centers, order, &axes, moves)?;
            count += block.nrows();
            held.push(block);
            if count > most {
                let triangle = householder_r(stack(&held));
                count = triangle.nrows();
                held = vec![triangle];
            }
        }
        Ok(if held.len() == 1 { held.swap_remove(0) } else { stack(&held) })
    }

    /// The rows of [`Self::rows`] for some of the centers, in the coefficients of the smooth.
    ///
    /// The transform acts on the operator, before anything is squared. A Gram transformed after it
    /// is a difference of its entries wherever the transform removes most of the operator, as at a
    /// long length scale, and its rounding exceeds its small eigenvalues.
    fn block(
        &self,
        centers: Range<usize>,
        order: usize,
        axes: &[(Vec<usize>, f64)],
        moves: &[KernelMove],
    ) -> Result<Array2<f64>, BasisError> {
        let (p, d) = self.centers.dim();
        let mut raw = Array2::<f64>::zeros((centers.len() * axes.len(), moves.len() * p));
        raw.axis_chunks_iter_mut(Axis(0), axes.len())
            .into_par_iter()
            .zip(centers)
            .try_for_each(|(mut rows, k)| -> Result<(), BasisError> {
                for j in 0..p {
                    let aniso = self.aniso_log_scales.as_deref();
                    let r = center_distance(self.centers.view(), k, j, aniso);
                    if r == 0.0 && order % 2 == 1 {
                        continue;
                    }
                    let h: SmallVec<[f64; 4]> = (0..d)
                        .map(|axis| self.centers[[k, axis]] - self.centers[[j, axis]])
                        .collect();
                    let ladder =
                        MaternLadder::new(r, self.length_scale, self.nu, self.decay(order))?;
                    let pair = KernelPair::new(&ladder, order, r, &h, &self.weights);
                    for (row, (axes, multiplicity)) in axes.iter().enumerate() {
                        for (side, &along) in moves.iter().enumerate() {
                            rows[[row, side * p + j]] = multiplicity * pair.entry(axes, along);
                        }
                    }
                }
                Ok(())
            })?;
        if raw.iter().any(|entry| !entry.is_finite()) {
            crate::bail_invalid_basis!(
                "the derivative of order {order} of a Matérn kernel with nu={:?} and length scale \
                 {} is not finite between two of its centers",
                self.nu,
                self.length_scale
            );
        }
        if self.transform.is_none() && !self.include_intercept {
            return Ok(raw);
        }
        let columns = self.columns();
        let kernel_columns = columns - usize::from(self.include_intercept);
        let mut block = Array2::<f64>::zeros((raw.nrows(), moves.len() * columns));
        for (side, along) in moves.iter().enumerate() {
            let raw = raw.slice(s![.., side * p..(side + 1) * p]);
            let mut place = block.slice_mut(s![.., side * columns..(side + 1) * columns]);
            let mut kernel = place.slice_mut(s![.., ..kernel_columns]);
            match &self.transform {
                Some(z) => kernel.assign(&fast_ab(&raw, z)),
                None => kernel.assign(&raw),
            }
            if self.include_intercept && order == 0 && matches!(along, KernelMove::Stay) {
                place.column_mut(kernel_columns).fill(1.0);
            }
        }
        Ok(block)
    }

    /// The normalized penalties, one for each order.
    pub(crate) fn candidates(&self) -> Result<Vec<PenaltyCandidate>, BasisError> {
        let sources = [
            PenaltySource::OperatorMass,
            PenaltySource::OperatorTension,
            PenaltySource::OperatorStiffness,
            PenaltySource::OperatorThirdOrder,
        ];
        self.nu
            .penalty_orders()
            .zip(sources)
            .map(|(order, source)| {
                collocation_operator_penalty_candidate(
                    &self.value(order)?,
                    source,
                    self.decay(order),
                    "Matérn operator penalty",
                )
            })
            .collect()
    }

    /// The first and the second derivatives of the penalties in `ψ = ln(1/ℓ)`. An operator that is
    /// zero throughout makes no penalty (`filter_penalty_candidates`) and has none.
    pub(crate) fn scale_derivatives(
        &self,
    ) -> Result<(Vec<PenaltyPsiDerivative>, Vec<PenaltyPsiDerivative>), BasisError> {
        let columns = self.columns();
        let moves = [KernelMove::Stay, KernelMove::Scale, KernelMove::ScaleTwice];
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for order in self.nu.penalty_orders() {
            let rows = self.rows(order, &moves, true)?;
            let [value, slope, bend] = [0, 1, 2].map(|side| {
                rows.slice(s![.., side * columns..(side + 1) * columns]).to_owned()
            });
            let Some(operator) = NormalizedOperator::new(&value) else { continue };
            let slope = operator.slope(slope);
            second.push(operator.second(&slope, &slope, bend));
            first.push(operator.derivative(&slope));
        }
        Ok((first, second))
    }

    /// The first and the second derivatives of the penalties in the `ψ_e` of each axis, the pairs
    /// of axes, and the source of their mixed derivatives. There is one block for every order, also
    /// for an operator that is zero throughout: the caller picks the blocks of the penalties it
    /// kept by their place among [`Self::candidates`].
    pub(crate) fn axis_derivatives(
        self,
    ) -> Result<
        (
            Vec<(Vec<PenaltyPsiDerivative>, Vec<PenaltyPsiDerivative>)>,
            Vec<(usize, usize)>,
            AnisoPenaltyCrossProvider,
        ),
        BasisError,
    > {
        let d = self.centers.ncols();
        let columns = self.columns();
        let zero = move || PenaltyPsiDerivative::from(Array2::<f64>::zeros((columns, columns)));
        let moves: Vec<KernelMove> = std::iter::once(KernelMove::Stay)
            .chain((0..d).map(KernelMove::Axis))
            .chain((0..d).map(|axis| KernelMove::Axes(axis, axis)))
            .collect();
        let mut per_axis = vec![(Vec::new(), Vec::new()); d];
        let mut operators = Vec::new();
        for order in self.nu.penalty_orders() {
            // The mixed derivatives come later and need the same rows, so these are not folded.
            let rows = self.rows(order, &moves, false)?;
            let side = |side: usize| {
                rows.slice(s![.., side * columns..(side + 1) * columns]).to_owned()
            };
            let operator = NormalizedOperator::new(&side(0));
            let mut slopes = Vec::with_capacity(d);
            for (axis, (first, second)) in per_axis.iter_mut().enumerate() {
                let Some(operator) = &operator else {
                    first.push(zero());
                    second.push(zero());
                    continue;
                };
                let slope = operator.slope(side(1 + axis));
                second.push(operator.second(&slope, &slope, side(1 + d + axis)));
                first.push(operator.derivative(&slope));
                slopes.push(slope);
            }
            operators.push(operator.map(|operator| (operator, slopes)));
        }
        let pairs = (0..d).flat_map(|a| (a + 1..d).map(move |b| (a, b))).collect();
        let mixed = AnisoPenaltyCrossProvider::new(move |a: usize, b: usize| {
            if a == b || a.max(b) >= d {
                return Ok(Vec::new());
            }
            self.nu
                .penalty_orders()
                .zip(&operators)
                .map(|(order, operator)| {
                    let Some((operator, slopes)) = operator else { return Ok(zero()) };
                    let mixed = self.rows(order, &[KernelMove::Axes(a, b)], false)?;
                    Ok(operator.second(&slopes[a], &slopes[b], mixed))
                })
                .collect()
        });
        Ok((per_axis, pairs, mixed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY_NU: [MaternNu; 5] = [
        MaternNu::Half,
        MaternNu::ThreeHalves,
        MaternNu::FiveHalves,
        MaternNu::SevenHalves,
        MaternNu::NineHalves,
    ];

    /// The first derivative of `f` at 0, with an error of the order of `h⁴`.
    fn slope(f: impl Fn(f64) -> f64) -> f64 {
        let h = 1e-3;
        (8.0 * (f(h) - f(-h)) - f(2.0 * h) + f(-2.0 * h)) / (12.0 * h)
    }

    #[track_caller]
    fn assert_near(got: f64, expected: f64, tolerance: f64, what: &str) {
        let limit = tolerance * (1.0 + expected.abs());
        assert!((got - expected).abs() <= limit, "{what}: {got:e} is not {expected:e}");
    }

    /// A displacement from a center, the metric `w_a = e^{2ψ_a}` and `ψ = ln(1/ℓ)`.
    #[derive(Clone, Copy)]
    struct Place {
        nu: MaternNu,
        h: [f64; 3],
        axis_psi: [f64; 3],
        psi: f64,
    }

    impl Place {
        fn away_from_a_center(nu: MaternNu) -> Self {
            Self { nu, h: [0.4, -0.7, 0.3], axis_psi: [0.2, -0.3, 0.1], psi: 0.1 }
        }

        fn distance(&self) -> f64 {
            stable_euclidean_norm(self.h.iter().zip(&self.axis_psi).map(|(h, psi)| h * psi.exp()))
        }

        fn entry(&self, axes: &[usize], along: KernelMove) -> f64 {
            let weights = self.axis_psi.map(|psi| (2.0 * psi).exp());
            let r = self.distance();
            let ladder = MaternLadder::new(r, (-self.psi).exp(), self.nu, 0.0).expect("a ladder");
            KernelPair::new(&ladder, axes.len(), r, &self.h, &weights).entry(axes, along)
        }
    }

    /// From the kernel up: the derivative of each order in space is the slope of the one before,
    /// in a metric with three different weights.
    #[test]
    fn every_derivative_in_space_is_the_slope_of_the_one_before() {
        for nu in EVERY_NU {
            let place = Place::away_from_a_center(nu);
            let kernel = matern_kernel_from_distance(place.distance(), (-place.psi).exp(), nu);
            let value = place.entry(&[], KernelMove::Stay);
            assert_near(value, kernel.expect("the kernel"), 1e-14, "the kernel");
            for (mut axes, _) in (0..3).flat_map(|order| symmetric_rows(order, 3)) {
                for axis in 0..3 {
                    let expected = slope(|t| {
                        let mut moved = place;
                        moved.h[axis] += t;
                        moved.entry(&axes, KernelMove::Stay)
                    });
                    axes.push(axis);
                    let what = format!("nu={nu:?}, axes {axes:?}");
                    assert_near(place.entry(&axes, KernelMove::Stay), expected, 1e-8, &what);
                    axes.pop();
                }
            }
        }
    }

    #[test]
    fn every_move_is_the_slope_in_its_length_scale() {
        for nu in EVERY_NU {
            let place = Place::away_from_a_center(nu);
            for (axes, _) in (0..4).flat_map(|order| symmetric_rows(order, 3)) {
                let check = |along: KernelMove, before: KernelMove, moved: &dyn Fn(f64) -> Place| {
                    let expected = slope(|t| moved(t).entry(&axes, before));
                    let what = format!("nu={nu:?}, axes {axes:?}, {along:?}");
                    assert_near(place.entry(&axes, along), expected, 1e-8, &what);
                };
                let scaled = |t: f64| Place { psi: place.psi + t, ..place };
                check(KernelMove::Scale, KernelMove::Stay, &scaled);
                check(KernelMove::ScaleTwice, KernelMove::Scale, &scaled);
                for e in 0..3 {
                    let stretched = |t: f64| {
                        let mut moved = place;
                        moved.axis_psi[e] += t;
                        moved
                    };
                    check(KernelMove::Axis(e), KernelMove::Stay, &stretched);
                    for other in 0..3 {
                        check(KernelMove::Axes(other, e), KernelMove::Axis(other), &stretched);
                    }
                }
            }
        }
    }

    fn scattered_centers(p: usize, d: usize) -> Array2<f64> {
        Array2::from_shape_fn((p, d), |(k, axis)| {
            ((k + 1) as f64 * [0.754_877, 0.569_840, 0.381_966][axis]).fract()
        })
    }

    fn largest(matrix: &Array2<f64>) -> f64 {
        matrix.iter().fold(0.0_f64, |held, value| held.max(value.abs()))
    }

    /// The rows are those of a symmetric tensor and are folded where they are many. Their Gram is
    /// the one of all derivatives, each written out, in the coefficients of the smooth.
    #[test]
    fn an_operator_has_the_gram_of_the_whole_tensor() {
        let (p, d, nu, length_scale) = (8, 3, MaternNu::FiveHalves, 0.8);
        let centers = scattered_centers(p, d);
        let eta = [0.2, -0.3, 0.1];
        let weights = centered_aniso_metric_weights(&eta);
        let z = Array2::from_shape_fn((p, p - 2), |(i, j)| ((3 * i + 5 * j) as f64).sin());
        let operators =
            MaternOperators::new(centers.view(), length_scale, nu, true, Some(&z), Some(&eta))
                .expect("operators");
        for order in 0..4 {
            let tuples = d.pow(order as u32);
            let mut whole = Array2::<f64>::zeros((p * tuples, p));
            for ((row, j), entry) in whole.indexed_iter_mut() {
                let (k, tuple) = (row / tuples, row % tuples);
                let axes: Vec<usize> =
                    (0..order).map(|place| tuple / d.pow(place as u32) % d).collect();
                let h: Vec<f64> = (0..d).map(|a| centers[[k, a]] - centers[[j, a]]).collect();
                let r = center_distance(centers.view(), k, j, Some(&eta));
                let ladder = MaternLadder::new(r, length_scale, nu, 0.0).expect("a ladder");
                let pair = KernelPair::new(&ladder, order, r, &h, &weights);
                *entry = pair.entry(&axes, KernelMove::Stay);
            }
            let mut expected = Array2::<f64>::zeros((p * tuples, p - 1));
            expected.slice_mut(s![.., ..p - 2]).assign(&whole.dot(&z));
            if order == 0 {
                expected.column_mut(p - 2).fill(1.0);
            }
            let expected = expected.t().dot(&expected);
            let rows = operators.value(order).expect("an operator");
            assert!(rows.nrows() <= 5 * (p - 1) + p, "order {order}: {} rows", rows.nrows());
            let gram = rows.t().dot(&rows) * (-2.0 * operators.decay(order)).exp();
            let gap = largest(&(&gram - &expected)) / largest(&expected);
            assert!(gap <= 1e-12, "order {order}: the Grams differ by {gap:.3e}");
        }
    }

    /// Which penalties there are depends on `ν` alone: ν = 1/2 has a cusp at each center and keeps
    /// the value (#707), and a metric never removes an operator (#2953).
    #[test]
    fn the_penalties_depend_on_the_smoothness_alone() {
        let centers = scattered_centers(7, 2);
        let eta = [0.2, -0.2];
        for (nu, count) in EVERY_NU.into_iter().zip([1, 3, 4, 4, 4]) {
            for aniso in [None, Some(&eta[..])] {
                let penalties = matern_operator_penalty_triplet_at_length_scale(
                    centers.view(), None, None, nu, false, aniso, 0.8,
                )
                .expect("the penalties");
                assert_eq!(penalties.active.len(), count, "nu={nu:?}, {aniso:?}");
                let operators =
                    || MaternOperators::new(centers.view(), 0.8, nu, false, None, aniso).unwrap();
                let (first, second) = operators().scale_derivatives().expect("derivatives");
                assert_eq!((first.len(), second.len()), (count, count), "nu={nu:?}, {aniso:?}");
                let (per_axis, pairs, _) = operators().axis_derivatives().expect("derivatives");
                assert_eq!(pairs, vec![(0, 1)]);
                assert!(per_axis.iter().all(|(a, b)| (a.len(), b.len()) == (count, count)));
            }
        }
    }

    /// The penalties hold at every length scale. A transform that removes the linear functions
    /// removes the leading part of the third order at a long one, and the penalty was refused as
    /// indefinite when it was made from the Gram. At a very short one every entry of an odd order
    /// is too small for `f64`, and the penalty has a limit there, which keeps the nearest pairs of
    /// centers alone.
    #[test]
    fn the_penalties_hold_at_any_length_scale() {
        let centers = Array2::from_shape_fn((25, 2), |(i, axis)| {
            let (row, col) = (i / 5, i % 5);
            [row as f64 + 0.1 * (col as f64).sin(), col as f64 + 0.2 * (row as f64).cos()][axis]
        });
        let linear = polynomial_block_from_order(centers.view(), DuchonNullspaceOrder::Linear);
        let z = kernel_constraint_nullspace_from_matrix(linear.view()).expect("a transform");
        // The nearest pairs are the second and third center of each row of the grid.
        let nearest = Array2::from_shape_fn((25, 25), |(i, j)| {
            if i == j && matches!(i % 5, 1 | 2) { 1.0 } else { 0.0 }
        });
        let limit = normalize_penalty(&z.t().dot(&nearest).dot(&z)).0;
        for nu in [MaternNu::FiveHalves, MaternNu::SevenHalves, MaternNu::NineHalves] {
            let losing_digits = nearest_decay(centers.view(), None, 1.0, nu) / 720.0;
            for length_scale in [1e-9, 1e-4, losing_digits, 0.3, 3.0, 100.0, 1000.0] {
                let operators =
                    MaternOperators::new(centers.view(), length_scale, nu, true, Some(&z), None)
                        .expect("operators");
                let penalties = operators.candidates().expect("the penalties");
                assert_eq!(penalties.len(), 4);
                for order in [1, 3] {
                    let penalty = penalties[order].matrix.dense();
                    assert!(penalty.column(z.ncols()).iter().all(|&value| value == 0.0));
                    if length_scale > 1e-4 {
                        continue;
                    }
                    let kernel = penalty.slice(s![..z.ncols(), ..z.ncols()]);
                    let gap = largest(&(&kernel - &limit));
                    // Two distances that are equal but for the rounding of the centers differ in
                    // their exponents by that rounding times the exponent.
                    let tolerance = 1e-9_f64.max(32.0 * f64::EPSILON * operators.decay(order));
                    assert!(
                        gap <= tolerance,
                        "nu={nu:?}, length scale {length_scale}, order {order}: gap {gap:.3e}"
                    );
                }
            }
        }
    }

    /// Moving the weights of all axes together is moving the length scale. The derivatives in the
    /// axes therefore sum to those in `ψ`, also where the decay to the nearest center is too small
    /// for `f64`.
    #[test]
    fn the_axis_derivatives_sum_to_those_of_the_length_scale() {
        let centers = scattered_centers(6, 2);
        let eta = [0.25, -0.25];
        for nu in [MaternNu::FiveHalves, MaternNu::SevenHalves, MaternNu::NineHalves] {
            for decay in [2.0, 200.0, 720.0, 5000.0] {
                let length_scale = nearest_decay(centers.view(), Some(&eta), 1.0, nu) / decay;
                let operators = || {
                    MaternOperators::new(centers.view(), length_scale, nu, false, None, Some(&eta))
                        .expect("operators")
                };
                let (first, second) = operators().scale_derivatives().expect("derivatives");
                let (per_axis, _, mixed) = operators().axis_derivatives().expect("derivatives");
                let mixed = mixed.evaluate(0, 1).expect("the mixed derivatives");
                assert_eq!([first.len(), per_axis[0].0.len(), mixed.len()], [4; 3]);
                for block in 0..4 {
                    let first_sum = &per_axis[0].0[block].matrix + &per_axis[1].0[block].matrix;
                    let second_sum = &per_axis[0].1[block].matrix
                        + &per_axis[1].1[block].matrix
                        + &mixed[block].matrix * 2.0;
                    // Each derivative brings the exponent down once, and its rounding with it.
                    let sums = [(first_sum, &first), (second_sum, &second)];
                    for (order, (sum, whole)) in (1..).zip(sums) {
                        let gap = largest(&(&sum - &whole[block].matrix));
                        assert!(
                            gap <= 1e-12 * (1.0 + decay).powi(order),
                            "nu={nu:?}, decay {decay}, block {block}, order {order}: {gap:.3e}"
                        );
                    }
                }
            }
        }
    }

    /// Every penalty has norm 1 and the derivatives its value has, at every length scale a search
    /// can visit (#979). `decay` is `√(2ν)/ℓ` times the distance of the nearest centers. The
    /// entries of an operator `D` are about `exp(−decay)`: the norm of its Gram leaves the range of
    /// `f64` from about 186 on, the Gram from about 354, `D` itself at 745. The gaps between the
    /// centers differ by little, so their ratios still move at the shortest length scale.
    #[test]
    fn a_matern_penalty_and_its_derivatives_hold_at_every_length_scale_979() {
        let centers = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 2.003, 3.001]).expect("shape");
        let norm = |matrix: &Array2<f64>| stable_euclidean_norm(matrix.iter().copied());
        let at = |psi: f64| {
            MaternOperators::new(
                centers.view(), (-psi).exp(), MaternNu::FiveHalves, false, None, None,
            )
            .expect("operators")
        };
        for decay in [20.0, 40.0, 120.0, 185.0, 190.0, 250.0, 352.0, 357.0, 500.0, 700.0, 730.0] {
            let psi = (decay / 5.0_f64.sqrt()).ln();
            let value = |psi: f64| -> Vec<Array2<f64>> {
                let penalties = at(psi).candidates().expect("penalties");
                penalties.iter().map(|penalty| penalty.matrix.dense().to_owned()).collect()
            };
            let derivatives = |psi: f64| at(psi).scale_derivatives().expect("derivatives");
            let step = 1e-4;
            let (low, middle, high) = (value(psi - step), value(psi), value(psi + step));
            let (first, second) = derivatives(psi);
            let (first_low, first_high) = (derivatives(psi - step).0, derivatives(psi + step).0);
            assert_eq!((middle.len(), first.len(), second.len()), (4, 4, 4), "decay {decay}");
            for block in 0..4 {
                let size = norm(&middle[block]);
                assert!((size - 1.0).abs() < 1e-12, "decay {decay}, block {block}: norm {size}");
                for (name, exact, difference) in [
                    ("first", &first[block].matrix, (&high[block] - &low[block]) / (2.0 * step)),
                    (
                        "second",
                        &second[block].matrix,
                        (&first_high[block].matrix - &first_low[block].matrix) / (2.0 * step),
                    ),
                ] {
                    let gap = norm(&(exact - &difference));
                    assert!(
                        gap < 1e-5 * (1.0 + norm(&difference)),
                        "decay {decay}, block {block}: the {name} derivative is off by {gap:.3e} \
                         of {:.3e}",
                        norm(&difference)
                    );
                }
            }
            // Not a comparison of zeros: the tension penalty and the third-order one move.
            assert!(
                decay < 100.0 || [1, 3].iter().all(|&block| norm(&first[block].matrix) > 1e-3),
                "decay {decay}"
            );
            for (block, (slope, bend)) in first.iter().zip(&second).enumerate() {
                let (factor, _) = &slope.factors[0];
                let whole = Array2::<f64>::eye(factor.ncols());
                let gaps = [
                    norm(&(&factor.t().dot(&**factor) - &middle[block])),
                    norm(&(&slope.within(whole.view()) - &slope.matrix)),
                    norm(&(&bend.within(whole.view()) - &bend.matrix)) / (1.0 + decay),
                ];
                assert_eq!((slope.factors.len(), bend.factors.len()), (1, 2));
                assert!(
                    gaps.iter().all(|&gap| gap < 1e-12 * (1.0 + decay)),
                    "decay {decay}, block {block}: the factors give another penalty or \
                     derivative: {gaps:?}"
                );
            }
        }
    }
}
