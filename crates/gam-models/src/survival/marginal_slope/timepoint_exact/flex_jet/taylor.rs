//! Truncated Taylor polynomials: the [`FlexJet`] that carries every derivative of a flexible row at
//! once, so that a row is expanded once and not once per contraction direction.
//!
//! A polynomial holds the coefficients `∂^α f / α!` of its monomials of degree 1 to `ORDER`, block
//! by block of equal degree. Products truncate, so the algebra is exact through `ORDER`.

use super::*;
use gam_runtime::resource::{Governed, MemoryGovernor};
use std::sync::{Arc, OnceLock};

/// The highest derivative order a flexible row is asked for.
pub(crate) const MAX_ORDER: usize = 5;

/// The polynomials of full degree a row holds at once: nine monomials in the motions of intercept
/// and slope, four coefficients of a cell, `F` and `D`, the root, the two indices, `χ`, and two
/// running sums.
const ROW_POLYNOMIALS: usize = 21;

/// `1/k!`.
const INVERSE_FACTORIAL: [f64; MAX_ORDER + 1] =
    [1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0];

/// The monomials of degree 1 to the layout's order and the places of their products.
///
/// A monomial of degree `k` is its sorted variable list `v_1 ≤ … ≤ v_k`, and its rank among those
/// of its degree is `Σ_j C(v_j + j − 1, j)`. The rank does not depend on the number of variables:
/// the monomials in the first `m` variables come first in every degree. So one layout serves
/// polynomials in any number of variables up to its own.
pub(crate) struct TaylorLayout {
    variables: usize,
    /// `counts[m][k] = C(m + k − 1, k)`, the number of monomials of degree `k` in `m` variables.
    counts: Vec<[usize; MAX_ORDER + 1]>,
    /// `factors[k]` holds the variable lists of the monomials of degree `k`, one after the other.
    factors: [Vec<u8>; MAX_ORDER + 1],
    /// `products[i − 1][j − 1]`, `i ≤ j`: the rank of the product of the monomials `a` of degree `i`
    /// and `b` of degree `j`, at `a·counts[variables][j] + b`.
    products: [[Vec<u32>; MAX_ORDER - 1]; MAX_ORDER / 2],
}

/// A layout with the memory its tables hold.
pub(crate) type GovernedTaylorLayout = Arc<Governed<TaylorLayout>>;

/// The layouts of one family's rows: one for each order, made at the first row of that order. The
/// tables of the fifth order are many times those of the fourth, and few fits read them.
#[derive(Default)]
pub(crate) struct TaylorLayouts([OnceLock<Result<GovernedTaylorLayout, String>>; MAX_ORDER]);

pub(crate) type SharedTaylorLayout = Arc<TaylorLayouts>;

impl TaylorLayouts {
    /// The layout for the derivatives through `order` in `variables` primaries, or the refusal of
    /// rows whose derivatives the memory budget does not hold.
    pub(crate) fn through(
        &self,
        order: usize,
        variables: usize,
    ) -> Result<GovernedTaylorLayout, String> {
        self.0[order - 1]
            .get_or_init(|| TaylorLayout::within(MemoryGovernor::global(), order, variables))
            .clone()
    }
}

impl TaylorLayout {
    fn within(
        governor: &MemoryGovernor,
        order: usize,
        variables: usize,
    ) -> Result<GovernedTaylorLayout, String> {
        let refusal = |reason: String| {
            format!(
                "the derivatives through order {order} of a flexible survival row with {variables} \
                 primaries do not fit: {reason}. Fewer internal knots in the score warp or the link \
                 deviation make them fewer"
            )
        };
        let [tables, row] = Self::bytes(order, variables)
            .ok_or_else(|| refusal("there are more than the tables can number".to_string()))?;
        let reserve = |bytes: usize| {
            governor
                .try_reserve(bytes, "derivatives of flexible survival rows")
                .map_err(|error| refusal(error.to_string()))
        };
        // The rows of a pass come and go, so their share is given back at once; the tables stay.
        let pass = row.saturating_mul(rayon::current_num_threads());
        drop(reserve(pass.saturating_add(tables))?);
        Ok(Arc::new(reserve(tables)?.bind(Self::new(order, variables))))
    }

    /// The bytes of the tables through `order` and of one row's polynomials, or `None` where a
    /// variable or a rank exceeds its type.
    fn bytes(order: usize, variables: usize) -> Option<[usize; 2]> {
        u8::try_from(variables).ok()?;
        let mut counts = vec![1_usize];
        for k in 1..=order {
            counts.push(counts[k - 1].checked_mul(variables + k - 1)? / k);
        }
        u32::try_from(counts[order]).ok()?;
        let mut tables = 0_usize;
        for i in 1..=order {
            tables = tables.saturating_add(counts[i].saturating_mul(i));
            for j in i..=order - i {
                let ranks = counts[i].saturating_mul(counts[j]);
                tables = tables.saturating_add(ranks.saturating_mul(size_of::<u32>()));
            }
        }
        let row = counts.iter().sum::<usize>().saturating_mul(ROW_POLYNOMIALS * size_of::<f64>());
        Some([tables, row])
    }

    fn new(order: usize, variables: usize) -> Self {
        let mut counts = vec![[0; MAX_ORDER + 1]; variables + 1];
        counts[0][0] = 1;
        for m in 1..=variables {
            counts[m][0] = 1;
            for k in 1..=order {
                counts[m][k] = counts[m - 1][k] + counts[m][k - 1];
            }
        }
        let mut factors: [Vec<u8>; MAX_ORDER + 1] = std::array::from_fn(|_| Vec::new());
        for k in 1..=order {
            let mut lists = Vec::with_capacity(k * counts[variables][k]);
            for last in 0..variables {
                for lower in 0..counts[last + 1][k - 1] {
                    lists.extend_from_slice(&factors[k - 1][lower * (k - 1)..(lower + 1) * (k - 1)]);
                    lists.push(last as u8);
                }
            }
            factors[k] = lists;
        }
        let mut layout = Self { variables, counts, factors, products: Default::default() };
        layout.products = std::array::from_fn(|i| {
            std::array::from_fn(|j| layout.product_ranks(i + 1, j + 1, order))
        });
        layout
    }

    /// The table of [`Self::products`] for the degrees `i` and `j`, empty where no polynomial
    /// through `order` reads it.
    fn product_ranks(&self, i: usize, j: usize, order: usize) -> Vec<u32> {
        if i > j || i + j > order {
            return Vec::new();
        }
        let mut ranks = Vec::with_capacity(self.count(i) * self.count(j));
        for a in self.factors[i].chunks_exact(i) {
            for b in self.factors[j].chunks_exact(j) {
                let mut merged = [0_u8; MAX_ORDER];
                merged[..i].copy_from_slice(a);
                merged[i..i + j].copy_from_slice(b);
                merged[..i + j].sort_unstable();
                ranks.push(self.rank(merged[..i + j].iter().map(|v| usize::from(*v))) as u32);
            }
        }
        ranks
    }

    /// The rank of the monomial with these variables, given in ascending order.
    fn rank(&self, variables: impl Iterator<Item = usize>) -> usize {
        variables.enumerate().map(|(j, variable)| self.counts[variable][j + 1]).sum()
    }

    /// The number of monomials of degree `k` in all variables.
    fn count(&self, k: usize) -> usize {
        self.counts[self.variables][k]
    }
}

/// A polynomial through degree `ORDER` in the first `variables` variables of its layout.
#[derive(Clone)]
pub(super) struct Taylor<'l, const ORDER: usize> {
    layout: &'l TaylorLayout,
    variables: usize,
    value: f64,
    /// The degrees `low..=high` are stored, every other one from 1 on is zero.
    low: usize,
    high: usize,
    coefficients: Vec<f64>,
}

impl<'l, const ORDER: usize> Taylor<'l, ORDER> {
    /// The polynomial with this value and zeros in the degrees `low..=high`.
    pub(super) fn zeros(
        layout: &'l TaylorLayout,
        variables: usize,
        value: f64,
        low: usize,
        high: usize,
    ) -> Self {
        let length = (low..=high).map(|k| layout.counts[variables][k]).sum();
        Self { layout, variables, value, low, high, coefficients: vec![0.0; length] }
    }

    pub(super) fn constant(layout: &'l TaylorLayout, variables: usize, value: f64) -> Self {
        Self::zeros(layout, variables, value, 1, 0)
    }

    /// The variable `axis` at `value`.
    pub(super) fn variable(
        layout: &'l TaylorLayout,
        variables: usize,
        axis: usize,
        value: f64,
    ) -> Self {
        let mut out = Self::zeros(layout, variables, value, 1, 1);
        out.coefficients[axis] = 1.0;
        out
    }

    fn range(&self, degree: usize) -> std::ops::Range<usize> {
        let counts = &self.layout.counts[self.variables];
        let start = (self.low..degree).map(|k| counts[k]).sum();
        start..start + counts[degree]
    }

    fn block(&self, degree: usize) -> &[f64] {
        &self.coefficients[self.range(degree)]
    }

    fn block_mut(&mut self, degree: usize) -> &mut [f64] {
        let range = self.range(degree);
        &mut self.coefficients[range]
    }

    /// `Σ_i w_i·x_i` through degree `cap`, for polynomials in this one's variables.
    fn sum_through<'a>(&self, cap: usize, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self
    where
        'l: 'a,
    {
        let (low, high) = terms
            .clone()
            .filter(|(_, x)| x.low <= x.high.min(cap))
            .fold((1, 0), |(low, high), (_, x)| match high {
                0 => (x.low, x.high.min(cap)),
                _ => (low.min(x.low), high.max(x.high.min(cap))),
            });
        let mut out = Self::zeros(self.layout, self.variables, 0.0, low, high);
        for (weight, x) in terms {
            assert_eq!(x.variables, self.variables, "a sum of polynomials in different variables");
            out.value += weight * x.value;
            for degree in x.low..=x.high.min(cap) {
                for (sum, coefficient) in out.block_mut(degree).iter_mut().zip(x.block(degree)) {
                    *sum += weight * coefficient;
                }
            }
        }
        out
    }

    /// The product through degree `cap`.
    fn product_through(&self, other: &Self, cap: usize) -> Self {
        assert_eq!(self.variables, other.variables, "a product of polynomials in different variables");
        let spans = [
            (self.low, if other.value == 0.0 { 0 } else { self.high }),
            (other.low, if self.value == 0.0 { 0 } else { other.high }),
            (self.low + other.low, if self.high == 0 || other.high == 0 { 0 } else { self.high + other.high }),
        ];
        let (low, high) = spans
            .into_iter()
            .map(|(low, high)| (low, high.min(cap)))
            .filter(|(low, high)| low <= high)
            .fold((1, 0), |(low, high), (l, h)| if high == 0 { (l, h) } else { (low.min(l), high.max(h)) });
        let mut out =
            Self::zeros(self.layout, self.variables, self.value * other.value, low, high);
        for (weight, x) in [(other.value, self), (self.value, other)] {
            if weight != 0.0 {
                for degree in x.low..=x.high.min(cap) {
                    for (sum, coefficient) in out.block_mut(degree).iter_mut().zip(x.block(degree)) {
                        *sum += weight * coefficient;
                    }
                }
            }
        }
        for i in self.low..=self.high {
            for j in other.low..=other.high.min(cap.saturating_sub(i)) {
                // The block of lower degree picks the row of the table.
                let (rows, i, columns, j) = if i <= j {
                    (self.block(i), i, other.block(j), j)
                } else {
                    (other.block(j), j, self.block(i), i)
                };
                let table = &self.layout.products[i - 1][j - 1];
                let stride = self.layout.count(j);
                let target = out.block_mut(i + j);
                for (a, x) in rows.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    let ranks = &table[a * stride..a * stride + columns.len()];
                    for (rank, y) in ranks.iter().zip(columns) {
                        target[*rank as usize] += x * y;
                    }
                }
            }
        }
        out
    }

    /// Reads the polynomial's first variable as the intercept `a` and the others as the primaries
    /// `axes`, ascending, and adds the coefficient of `a^j` to `by_power[j]`.
    pub(super) fn split_intercept(&self, axes: &[usize], by_power: &mut [Self]) {
        by_power[0].value += self.value;
        for degree in self.low..=self.high {
            let factors = self.layout.factors[degree].chunks_exact(degree);
            for (monomial, coefficient) in factors.zip(self.block(degree)) {
                if *coefficient == 0.0 {
                    continue;
                }
                let power = monomial.iter().take_while(|variable| **variable == 0).count();
                if power == degree {
                    by_power[power].value += coefficient;
                } else {
                    let rest = monomial[power..].iter().map(|v| axes[usize::from(*v) - 1]);
                    let rank = self.layout.rank(rest);
                    by_power[power].block_mut(degree - power)[rank] += coefficient;
                }
            }
        }
    }

    /// `Σ_j by_power[j]·root^j` through degree `cap`, for a root without value.
    pub(super) fn substitute(by_power: &[Self], root: &Self, cap: usize) -> Self {
        let last = cap.min(by_power.len() - 1);
        (0..last).rev().fold(by_power[last].sum_through(cap - last, [(1.0, &by_power[last])].into_iter()), |sum, j| {
            let product = sum.product_through(root, cap - j);
            root.sum_through(cap - j, [(1.0, &product), (1.0, &by_power[j])].into_iter())
        })
    }

    /// The root `r(θ)`, `r(0) = 0`, of `Σ_j by_power[j]·r^j + rest = 0`. Each pass is a Newton step
    /// with the derivative at the origin, so it settles one more degree.
    pub(super) fn implicit_root(by_power: &[Self], rest: &Self) -> Self {
        let slope = by_power[1].value;
        let mut root = rest.constant_like(0.0);
        for degree in 1..=ORDER {
            let residual = Self::substitute(by_power, &root, degree);
            let step = -1.0 / slope;
            root = root
                .sum_through(degree, [(1.0, &root), (step, &residual), (step, rest)].into_iter())
                .with_value(0.0);
        }
        root
    }
}

impl<const ORDER: usize> JetField for Taylor<'_, ORDER> {
    fn value(&self) -> f64 {
        self.value
    }
    fn add(&self, o: &Self) -> Self {
        self.sum_through(ORDER, [(1.0, self), (1.0, o)].into_iter())
    }
    fn sub(&self, o: &Self) -> Self {
        self.sum_through(ORDER, [(1.0, self), (-1.0, o)].into_iter())
    }
    fn mul(&self, o: &Self) -> Self {
        self.product_through(o, ORDER)
    }
    fn neg(&self) -> Self {
        self.scale(-1.0)
    }
    fn scale(&self, s: f64) -> Self {
        let mut out = self.clone();
        out.value *= s;
        out.coefficients.iter_mut().for_each(|coefficient| *coefficient *= s);
        out
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        self.compose_unary_order5([d[0], d[1], d[2], d[3], d[4], 0.0])
    }
    fn constant_like(&self, v: f64) -> Self {
        Self::constant(self.layout, self.variables, v)
    }
    fn with_value(&self, v: f64) -> Self {
        Self { value: v, ..self.clone() }
    }
}

impl<const ORDER_: usize> FlexJet for Taylor<'_, ORDER_> {
    const ORDER: usize = ORDER_;

    fn scale_homogeneous_orders(&self, factors: [f64; 6]) -> Self {
        let mut out = self.with_value(factors[0] * self.value);
        for degree in self.low..=self.high {
            out.block_mut(degree).iter_mut().for_each(|c| *c *= factors[degree]);
        }
        out
    }

    /// `Σ_m d_m/m!·(x − x₀)^m` by Horner's rule. A partial sum that is still to be multiplied by
    /// `(x − x₀)^k` is needed only through degree `ORDER − k·low`.
    fn compose_unary_order5(&self, d: [f64; 6]) -> Self {
        let powers = if self.high == 0 { 0 } else { ORDER_ / self.low };
        let last = (0..=powers).rev().find(|m| d[*m] != 0.0).unwrap_or(0);
        let motion = self.with_value(0.0);
        (0..last).rev().fold(self.constant_like(d[last] * INVERSE_FACTORIAL[last]), |sum, m| {
            let mut next = sum.product_through(&motion, ORDER_ - m * self.low);
            next.value = d[m] * INVERSE_FACTORIAL[m];
            next
        })
    }

    fn combination<'a>(&self, terms: impl Iterator<Item = (f64, &'a Self)> + Clone) -> Self
    where
        Self: 'a,
    {
        self.sum_through(ORDER_, terms)
    }
}

/// Every partial derivative of one flexible row's negative log-likelihood in its primaries, from
/// the value to its expansion's order.
pub(crate) struct FlexRowDerivatives {
    layout: GovernedTaylorLayout,
    primaries: usize,
    /// `tensors[k]` holds the derivatives of order `k`, one per monomial of that degree.
    tensors: Vec<Vec<f64>>,
}

impl FlexRowDerivatives {
    pub(super) fn new<const ORDER: usize>(
        layout: &GovernedTaylorLayout,
        row: &Taylor<'_, ORDER>,
    ) -> Self {
        let tensors = std::iter::once(vec![row.value])
            .chain((1..=ORDER).map(|degree| {
                if degree < row.low || degree > row.high {
                    return vec![0.0; row.layout.counts[row.variables][degree]];
                }
                // A coefficient times α!, with α! built up along the runs of its sorted variables.
                let factors = row.layout.factors[degree].chunks_exact(degree);
                factors
                    .zip(row.block(degree))
                    .map(|(monomial, coefficient)| {
                        let (mut factorial, mut run) = (1.0, 1.0);
                        for pair in monomial.windows(2) {
                            run = if pair[0] == pair[1] { run + 1.0 } else { 1.0 };
                            factorial *= run;
                        }
                        factorial * coefficient
                    })
                    .collect()
            }))
            .collect();
        Self { layout: Arc::clone(layout), primaries: row.variables, tensors }
    }

    /// `Σ_c T[…, c]·direction[c]` of a symmetric tensor of order `k`, itself of order `k − 1 ≥ 1`.
    fn contract(&self, k: usize, tensor: &[f64], direction: &[f64]) -> Vec<f64> {
        assert_eq!(direction.len(), self.primaries, "a direction of another length than the row");
        let layout = &self.layout;
        let mut out = vec![0.0; layout.counts[self.primaries][k - 1]];
        let table = &layout.products[0][k - 2];
        let stride = layout.count(k - 1);
        for (axis, weight) in direction.iter().enumerate().filter(|(_, weight)| **weight != 0.0) {
            let ranks = &table[axis * stride..axis * stride + out.len()];
            for (sum, rank) in out.iter_mut().zip(ranks) {
                *sum += weight * tensor[*rank as usize];
            }
        }
        out
    }

    /// The symmetric matrix packed in a tensor of order two.
    fn matrix(&self, packed: &[f64]) -> Array2<f64> {
        let ranks = &self.layout.products[0][0];
        let stride = self.layout.count(1);
        Array2::from_shape_fn((self.primaries, self.primaries), |(a, b)| {
            packed[ranks[a * stride + b] as usize]
        })
    }

    pub(crate) fn value(&self) -> f64 {
        self.tensors[0][0]
    }

    pub(crate) fn gradient(&self) -> Array1<f64> {
        Array1::from(self.tensors[1].clone())
    }

    pub(crate) fn hessian(&self) -> Array2<f64> {
        self.matrix(&self.tensors[2])
    }

    /// `Σ_c ℓ_abc u_c`.
    pub(crate) fn third(&self, u: &Array1<f64>) -> Array2<f64> {
        self.matrix(&self.contract(3, &self.tensors[3], &u.to_vec()))
    }

    /// `Σ_cd ℓ_abcd u_c v_d`.
    pub(crate) fn fourth(&self, u: &Array1<f64>, v: &Array1<f64>) -> Array2<f64> {
        let along_u = self.contract(4, &self.tensors[4], &u.to_vec());
        self.matrix(&self.contract(3, &along_u, &v.to_vec()))
    }

    /// `Σ_c ℓ_abce u_c` for every primary `e`.
    pub(crate) fn fourth_axes(&self, u: &Array1<f64>) -> Vec<Array2<f64>> {
        self.slices(&self.contract(4, &self.tensors[4], &u.to_vec()))
    }

    /// `Σ_cd ℓ_abcde u_c v_d` for every primary `e`.
    pub(crate) fn fifth_axes(&self, u: &Array1<f64>, v: &Array1<f64>) -> Vec<Array2<f64>> {
        let along_u = self.contract(5, &self.tensors[5], &u.to_vec());
        self.slices(&self.contract(4, &along_u, &v.to_vec()))
    }

    /// The matrices of a packed tensor of order three, one for each value of an index.
    fn slices(&self, packed: &[f64]) -> Vec<Array2<f64>> {
        let mut unit = vec![0.0; self.primaries];
        (0..self.primaries)
            .map(|axis| {
                unit[axis] = 1.0;
                let matrix = self.matrix(&self.contract(3, packed, &unit));
                unit[axis] = 0.0;
                matrix
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_math::nested_dual::Dual2;

    /// Two expressions with every operation the row program uses, on any carrier.
    fn program<J: FlexJet>(x: &[J]) -> J {
        let sum = x[0].combination([(0.7, &x[0]), (-1.3, &x[1]), (0.4, &x[3])].into_iter());
        let product = sum.mul(&x[2]).add(&x[1].mul(&x[1]).scale(0.3)).sub(&x[3]);
        let exponential = exp_jet(&product.scale(0.2));
        let quotient = exponential.mul(&recip(&add_const(&x[2].mul(&x[2]), 1.5)));
        add_const(&quotient.mul(&product), 0.25).neg()
    }

    const AT: [f64; 4] = [0.3, -0.2, 0.8, 0.5];

    fn expansion<const ORDER: usize>(layout: &SharedTaylorLayout) -> FlexRowDerivatives {
        let layout = layout.through(ORDER, 6).unwrap();
        let x: Vec<Taylor<'_, ORDER>> =
            (0..4).map(|i| Taylor::variable(&layout, 4, i, AT[i])).collect();
        FlexRowDerivatives::new(&layout, &program(&x))
    }

    /// The layout counts, ranks and multiplies as the exponents do.
    #[test]
    fn taylor_layout_ranks_are_the_positions_and_products_add_exponents() {
        let layout = TaylorLayout::new(MAX_ORDER, 5);
        for degree in 1..=MAX_ORDER {
            let lists: Vec<&[u8]> = layout.factors[degree].chunks_exact(degree).collect();
            assert_eq!(lists.len(), layout.count(degree));
            for (position, list) in lists.iter().enumerate() {
                assert_eq!(layout.rank(list.iter().map(|v| usize::from(*v))), position);
            }
        }
        for (i, j) in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3)] {
            let mut place = layout.products[i - 1][j - 1].iter();
            for a in layout.factors[i].chunks_exact(i) {
                for b in layout.factors[j].chunks_exact(j) {
                    let at = *place.next().unwrap() as usize * (i + j);
                    let mut both = [a, b].concat();
                    both.sort_unstable();
                    assert_eq!(&layout.factors[i + j][at..at + i + j], both.as_slice());
                }
            }
        }
    }

    /// The bytes asked for are those of the tables, and a budget they exceed refuses the rows by
    /// their number of primaries.
    #[test]
    fn taylor_layout_stays_within_its_memory_budget() {
        for order in 1..=MAX_ORDER {
            let layout = TaylorLayout::new(order, 7);
            let factors: usize = layout.factors.iter().map(Vec::len).sum();
            let ranks: usize = layout.products.iter().flatten().map(Vec::len).sum();
            let [tables, _] = TaylorLayout::bytes(order, 7).unwrap();
            assert_eq!(tables, factors + 4 * ranks);
        }
        // The largest rank that fits, C(222, 5) − 1, and the first one that does not.
        assert!(TaylorLayout::bytes(5, 218).is_some());
        assert!(TaylorLayout::bytes(5, 219).is_none());
        assert!(TaylorLayout::bytes(1, 256).is_none());
        let governor = MemoryGovernor::with_budget_bytes(1 << 30);
        assert!(TaylorLayout::within(&governor, 4, 12).is_ok());
        let refusal = TaylorLayout::within(&governor, 5, 110).err().unwrap();
        assert!(refusal.contains("110 primaries"), "{refusal}");
    }

    /// Through order four the derivatives are those of nested duals, an independent algebra: with
    /// `x + s·u + t·v` the channel of `s^i t^j` is the derivative along `i` times `u` and `j`
    /// times `v`.
    #[test]
    fn taylor_derivatives_match_nested_duals_through_order_four() {
        let row = expansion::<4>(&SharedTaylorLayout::default());
        let (u, v) = ([0.6, -1.1, 0.9, 0.2], [-0.4, 0.5, 0.7, 1.2]);
        let line = |value: f64, velocity: f64| Dual2 { v: value, g: velocity, h: 0.0 };
        let x: Vec<Dual2<Dual2<f64>>> = (0..4)
            .map(|i| Dual2 { v: line(AT[i], v[i]), g: line(u[i], 0.0), h: line(0.0, 0.0) })
            .collect();
        let nested = program(&x);
        let (u, v) = (Array1::from(u.to_vec()), Array1::from(v.to_vec()));
        let (gradient, hessian) = (row.gradient(), row.hessian());
        for (ours, theirs) in [
            (row.value(), nested.v.v),
            (gradient.dot(&u), nested.g.v),
            (gradient.dot(&v), nested.v.g),
            (u.dot(&hessian.dot(&v)), nested.g.g),
            (v.dot(&hessian.dot(&v)), nested.v.h),
            (v.dot(&row.third(&u).dot(&v)), nested.g.h),
            (u.dot(&row.third(&u).dot(&v)), nested.h.g),
            (v.dot(&row.fourth(&u, &u).dot(&v)), nested.h.h),
        ] {
            assert!((ours - theirs).abs() <= 1e-13 * (1.0 + theirs.abs()), "{ours} {theirs}");
        }
        for (axis, matrix) in row.fourth_axes(&u).iter().enumerate() {
            let unit = Array1::from_shape_fn(4, |i| f64::from(u8::from(i == axis)));
            for (a, b) in matrix.iter().zip(&row.fourth(&u, &unit)) {
                assert!((a - b).abs() <= 1e-13 * (1.0 + b.abs()), "axis {axis}: {a} {b}");
            }
        }
    }

    /// Orders four and five are the derivatives of order three along a line.
    #[test]
    fn taylor_orders_four_and_five_are_the_derivatives_of_order_three() {
        let layout = SharedTaylorLayout::default();
        let row = expansion::<5>(&layout);
        let u = Array1::from(vec![0.6, -1.1, 0.9, 0.2]);
        let v = Array1::from(vec![-0.4, 0.5, 0.7, 1.2]);
        let third = |t: f64| {
            let layout = layout.through(3, 6).unwrap();
            let x: Vec<Taylor<'_, 3>> =
                (0..4).map(|i| Taylor::variable(&layout, 4, i, AT[i] + t * v[i])).collect();
            FlexRowDerivatives::new(&layout, &program(&x)).third(&u)
        };
        // Five-point central differences, whose error is of fourth order in the step.
        let h = 1e-2;
        let samples = [third(-2.0 * h), third(-h), third(0.0), third(h), third(2.0 * h)];
        let first = [1.0, -8.0, 0.0, 8.0, -1.0].map(|w| w / (12.0 * h));
        let second = [-1.0, 16.0, -30.0, 16.0, -1.0].map(|w| w / (12.0 * h * h));
        let difference = |weights: [f64; 5]| {
            weights.iter().zip(&samples).fold(Array2::<f64>::zeros((4, 4)), |sum, (w, m)| sum + &(m * *w))
        };
        let fifth = row
            .fifth_axes(&u, &v)
            .iter()
            .zip(&v)
            .fold(Array2::<f64>::zeros((4, 4)), |sum, (matrix, weight)| sum + &(matrix * *weight));
        for (exact, numeric, bound) in [
            (row.fourth(&u, &v), difference(first), 1e-6),
            (fifth, difference(second), 1e-5),
        ] {
            let scale = exact.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            for (a, b) in exact.iter().zip(&numeric) {
                assert!((a - b).abs() <= bound * scale, "{a} {b} of {scale}");
            }
        }
    }

    /// The implicit root satisfies its equation through every degree.
    #[test]
    fn taylor_implicit_root_solves_its_equation() {
        let layout = TaylorLayout::new(MAX_ORDER, 4);
        let x: Vec<Taylor<'_, 5>> = (0..4).map(|i| Taylor::variable(&layout, 4, i, 0.0)).collect();
        // F(a, u, v, w) = 1.7·a + a·u − 0.6·a²·v + 0.2·a³ + u·v + 0.5·w + 0.3·a·w.
        let a = &x[0];
        let f = a.scale(1.7).add(&a.mul(&x[1])).sub(&a.mul(a).mul(&x[2]).scale(0.6));
        let f = f.add(&a.mul(a).mul(a).scale(0.2)).add(&x[1].mul(&x[2])).add(&x[3].scale(0.5));
        let f = f.add(&a.mul(&x[3]).scale(0.3));
        let axes = [0, 1, 3];
        let mut by_power: Vec<Taylor<'_, 5>> =
            (0..=5).map(|j| Taylor::zeros(&layout, 4, 0.0, 1, 5 - j)).collect();
        f.split_intercept(&axes, &mut by_power);
        let rest = x[2].mul(&x[2]).scale(0.9);
        let root = Taylor::implicit_root(&by_power, &rest);
        let left = Taylor::substitute(&by_power, &root, 5).add(&rest);
        assert!(root.coefficients.iter().any(|c| c.abs() > 1e-2));
        assert!(left.value.abs() <= 1e-15);
        assert!(left.coefficients.iter().all(|c| c.abs() <= 1e-14), "{:?}", left.coefficients);
    }
}
