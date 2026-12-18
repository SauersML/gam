//! The third and fourth derivatives of a flexible row's objective, traced against a Gram matrix over
//! two of their slots, in closed form.
//!
//! With `L = ∂(a(x), x)/∂x` and `Γ = L·G·Lᵀ`, a function `E(a, x)` followed along the calibration
//! has the traces
//!
//! ```text
//!     ⟨G, ∂³E⟩ = Lᵀ·E‴[Γ] + τ·ε + 2·a_xx·G·ε + E_a·⟨G, a_xxx⟩,
//!     ⟨G, ∂⁴E⟩ = Lᵀ·E⁗[Γ]·L + τ·K + E‴[Γ]_a·a_xx + E_aa·(τ·a_xx + 2·a_xx·G·a_xx)
//!              + sym(2·a_xx·G·K + ⟨G, a_xxx⟩·εᵀ) + 2·a_xxx[G·ε] + E_a·⟨G, a_xxxx⟩,
//!     τ = ⟨G, a_xx⟩,   ε = Lᵀ·E″·e_a,   K = Lᵀ·E‴[e_a]·L,   sym(M) = M + Mᵀ.
//! ```
//!
//! The calibration's traces vanish, which gives those of the intercept. The third derivatives of the
//! calibration and of the observed index are needed along three directions of `(a, x)` alone, and
//! one seeded pass over the cells' moments carries them. What is left is `E⁗[Γ]`, a sum over the
//! law's nodes: at one score the index moves only along the [`FRAME`] directions of a [`Frame`], so
//! a node adds one small table. The cost does not depend on the rank of `G`.

use super::{
    CalibrationJet, FlexRow, Kink, LANES, Node, ObservedJet, OneSeed, RowScalar, Span, TERMS, lanes,
    power_derivatives, powers,
};
use ndarray::{Array1, Array2, ArrayView1, s};
use std::array::from_fn;

/// The coordinates `(a, b, t^m, σ^m)` the index reads on one cell.
const LOCAL: usize = 2 + 2 * TERMS;
/// The directions of a [`Frame`], and where each stands: `U`, `B`, `T` and the first of the `S`.
const FRAME: usize = 7;
const U: usize = 0;
const B: usize = 1;
const T: usize = 2;
const S: usize = 3;
/// A symmetric form over a [`Frame`]'s directions.
type Table = [[f64; FRAME]; FRAME];

/// The directions in which the unscaled index `u + b·h(z) + w(u)`, `u = a + b·z`, and its
/// derivatives move at one score, over the coordinates `(a, b, t^m, σ^m)`: `U = ∂u`, `B = ∂b`,
/// `T = (t^m)`, and from `S` on `(σ^m)` with its first three derivatives in `u`.
///
/// The index's gradient is `ζ = (1 + w′)·U + h·B + b·T + S`, and its higher derivatives are
/// `ζ′ = w″·U² + sym(B·T + U·S′)`, `ζ″ = w‴·U³ + sym(U²·S″)` and `ζ‴ = sym(U³·S‴)`, one term for
/// each place of the odd factor.
struct Frame {
    z: f64,
    t: [f64; TERMS],
    sigma: [[f64; TERMS]; 4],
}

impl Frame {
    /// Each direction's product with the columns of `rows`.
    #[inline]
    fn gather<const N: usize>(&self, rows: &[[f64; N]; LOCAL]) -> [[f64; N]; FRAME] {
        let mut out = [[0.0; N]; FRAME];
        let [a, b] = [&rows[0], &rows[1]];
        out[U] = from_fn(|n| a[n] + self.z * b[n]);
        out[B] = *b;
        for m in 0..TERMS {
            add(&mut out[T], self.t[m], &rows[2 + m]);
            for order in 0..=m {
                add(&mut out[S + order], self.sigma[order][m], &rows[2 + TERMS + m]);
            }
        }
        out
    }

    /// The directions' combinations with the columns of `rows`, the transpose of [`Self::gather`].
    #[inline]
    fn spread<const N: usize>(&self, rows: &[[f64; N]; FRAME]) -> [[f64; N]; LOCAL] {
        let mut out = [[0.0; N]; LOCAL];
        out[0] = rows[U];
        out[1] = from_fn(|n| self.z * rows[U][n] + rows[B][n]);
        for m in 0..TERMS {
            add(&mut out[2 + m], self.t[m], &rows[T]);
            for order in 0..=m {
                add(&mut out[2 + TERMS + m], self.sigma[order][m], &rows[S + order]);
            }
        }
        out
    }
}

/// `out += factor·row`.
#[inline(always)]
fn add<const N: usize>(out: &mut [f64; N], factor: f64, row: &[f64; N]) {
    for (out, &value) in out.iter_mut().zip(row) {
        *out += factor * value;
    }
}

#[inline(always)]
fn transposed<const N: usize, const M: usize>(rows: &[[f64; N]; M]) -> [[f64; M]; N] {
    from_fn(|n| from_fn(|m| rows[m][n]))
}

/// The index at one score, over its [`Frame`].
struct IndexJet {
    /// `ζ`, whose last three parts are zero.
    gradient: [f64; FRAME],
    /// `w″(u)` and `w‴(u)`.
    bend: f64,
    twist: f64,
}

impl IndexJet {
    /// `ζ′·v` for a vector `v` given by its products with the frame's directions.
    #[inline(always)]
    fn second(&self, v: &[f64; FRAME]) -> [f64; FRAME] {
        [self.bend * v[U] + v[S + 1], v[T], v[B], 0.0, v[U], 0.0, 0.0]
    }

    /// `F‴[Γ]` and `F⁗[Γ]` of a function `F(η)` with the derivatives `stack`, the first to the
    /// fourth, given the frame's Gram matrix under `Γ`.
    #[inline]
    fn traces(&self, gram: &Table, stack: [f64; 4]) -> ([f64; FRAME], Table) {
        let [f1, f2, f3, f4] = stack;
        let zeta = &self.gradient;
        let turned: [f64; FRAME] = from_fn(|i| (0..=S).map(|j| gram[i][j] * zeta[j]).sum());
        let square: f64 = (0..=S).map(|i| zeta[i] * turned[i]).sum();
        let second_turned = self.second(&turned);
        let second_trace = self.bend * gram[U][U] + 2.0 * (gram[B][T] + gram[U][S + 1]);
        let mut third_trace = [0.0; FRAME];
        third_trace[U] = self.twist * gram[U][U] + 2.0 * gram[U][S + 2];
        third_trace[S + 2] = gram[U][U];

        let third = from_fn(|i| {
            (f3 * square + f2 * second_trace) * zeta[i]
                + 2.0 * f2 * second_turned[i]
                + f1 * third_trace[i]
        });

        // `ζ′·Γ·ζ′`, then what multiplies `ζ`, `ζ′`, `ζ″[Γζ]` and `ζ‴[Γ]`.
        let half = gram.map(|row| self.second(&row));
        let mut fourth = transposed(&half).map(|column| self.second(&column).map(|value| 2.0 * f2 * value));
        let beside: [f64; FRAME] = from_fn(|i| {
            0.5 * (f4 * square + f3 * second_trace) * zeta[i]
                + 2.0 * f3 * second_turned[i]
                + f2 * third_trace[i]
        });
        for (i, row) in fourth.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry += beside[i] * zeta[j] + zeta[i] * beside[j];
            }
        }
        let along_second = f3 * square + f2 * second_trace;
        fourth[U][U] += along_second * self.bend
            + 2.0 * f2 * (self.twist * turned[U] + turned[S + 2])
            + 2.0 * f1 * gram[U][S + 3];
        for (i, j, value) in [
            (B, T, along_second),
            (U, S + 1, along_second),
            (U, S + 2, 2.0 * f2 * turned[U]),
            (U, S + 3, f1 * gram[U][U]),
        ] {
            fourth[i][j] += value;
            fourth[j][i] += value;
        }
        (third, fourth)
    }
}

/// `E‴[Γ]` and `E⁗[Γ]` over `(a, x)`.
struct Traces {
    third: Array1<f64>,
    fourth: Array2<f64>,
}

impl Traces {
    fn zeros(r: usize) -> Self {
        Self { third: Array1::zeros(r + 1), fourth: Array2::zeros((r + 1, r + 1)) }
    }
}

/// A line over `(a, x)` at the local coordinates of a cell with these spans.
fn restrict([score, link]: [&Span<'_>; 2], line: &[f64]) -> [f64; LOCAL] {
    let (score_line, link_line) = line[3..].split_at(score.columns[0].len());
    let (score, link) = (score.restrict(score_line), link.restrict(link_line));
    let mut out = [0.0; LOCAL];
    (out[0], out[1]) = (line[0], line[2]);
    out[2..2 + TERMS].copy_from_slice(&score);
    out[2 + TERMS..].copy_from_slice(&link);
    out
}

/// Adds local sums to a line over `(a, x)`, the transpose of [`restrict`].
fn lift([score, link]: [&Span<'_>; 2], sums: &[f64; LOCAL], line: &mut [f64]) {
    line[0] += sums[0];
    line[2] += sums[1];
    let (score_line, link_line) = line[3..].split_at_mut(score.columns[0].len());
    score.lift(&from_fn(|m| sums[2 + m]), score_line);
    link.lift(&from_fn(|m| sums[2 + TERMS + m]), link_line);
}

/// `Lᵀ·E·L` for a symmetric form `E` over `(a, x)`, its `x` block read in the upper triangle.
fn pulled(
    a_x: &Array1<f64>,
    aa: f64,
    ax: impl Fn(usize) -> f64,
    xx: impl Fn(usize, usize) -> f64,
) -> Array2<f64> {
    Array2::from_shape_fn((a_x.len(), a_x.len()), |(i, j)| {
        let (i, j) = (i.min(j), i.max(j));
        xx(i, j) + ax(i) * a_x[j] + a_x[i] * (ax(j) + aa * a_x[j])
    })
}

impl<V: RowScalar> CalibrationJet<V> {
    /// `Lᵀ·F″·L`, each entry read by `part`.
    fn pulled(&self, a_x: &Array1<f64>, part: impl Fn(V) -> f64) -> Array2<f64> {
        let r = a_x.len();
        pulled(a_x, part(self.aa), |i| part(self.ax[i]), |i, j| part(self.xx[i * r + j]))
    }
}

impl<V: RowScalar> ObservedJet<V> {
    /// `Lᵀ·η″·L`, each entry read by `part`.
    fn pulled(&self, a_x: &Array1<f64>, part: impl Fn(V) -> f64) -> Array2<f64> {
        let slope_row = |i: usize, j: usize| if i == 1 { part(self.bx[j]) } else { 0.0 };
        pulled(a_x, part(self.aa), |i| part(self.ax[i]), slope_row)
    }
}

impl FlexRow<'_> {
    /// `Σ_ab G_ab·∂³ℓ/∂x_a∂x_b∂x_c` and `Σ_ab G_ab·∂⁴ℓ/∂x_a∂x_b∂x_c∂x_d`, for a Gram matrix `G`
    /// given row-major and read through its symmetric part.
    pub(in crate::bms) fn traces(&self, gram: &[f64]) -> (Array1<f64>, Array2<f64>) {
        let r = self.r;
        let [_, l1, l2, l3, l4] = self.loss;
        let gram = Array2::from_shape_fn((r, r), |(i, j)| 0.5 * (gram[i * r + j] + gram[j * r + i]));
        let point = self.at_root();
        let (calibration, observed) = (self.calibration(&point, true), self.observed(&point));
        let inverse = 1.0 / calibration.a;
        let a_x = Array1::from(self.intercept_gradient(&calibration));
        // `ε` of the calibration and of the observed index.
        let along_a = |ax: &[f64], aa: f64| &ArrayView1::from(ax) + &(&a_x * aa);
        let calibration_along = along_a(&calibration.ax, calibration.aa);
        let observed_along = along_a(&observed.ax, observed.aa);
        let a_xx = calibration.pulled(&a_x, |value| value) * -inverse;
        let eta_x = &a_x * observed.a + &ArrayView1::from(&observed.x);
        let eta_xx = &a_xx * observed.a + &observed.pulled(&a_x, |value| value);
        let [a_trace, eta_trace] = [&a_xx, &eta_xx].map(|second| (&gram * second).sum());
        let eta_turned = gram.dot(&eta_x);
        let square = eta_x.dot(&eta_turned);
        let eta_xx_turned = eta_xx.dot(&eta_turned);

        let gram_a = gram.dot(&a_x);
        let mut lifted = Array2::zeros((r + 1, r + 1));
        lifted[[0, 0]] = a_x.dot(&gram_a);
        lifted.slice_mut(s![0, 1..]).assign(&gram_a);
        lifted.slice_mut(s![1.., 0]).assign(&gram_a);
        lifted.slice_mut(s![1.., 1..]).assign(&gram);
        let of_calibration = self.calibration_traces(&lifted);
        let of_observed = self.observed_traces(&lifted);

        // All of `⟨G, ∂³E⟩` but `E_a·⟨G, a_xxx⟩`.
        let known_third = |third: &Array1<f64>, along: &Array1<f64>| {
            &a_x * third[0]
                + &third.slice(s![1..])
                + &(along * a_trace)
                + &(a_xx.dot(&gram.dot(along)) * 2.0)
        };
        let a_third = known_third(&of_calibration.third, &calibration_along) * -inverse;
        let eta_third = known_third(&of_observed.third, &observed_along) + &(&a_third * observed.a);
        let third = &eta_x * (l3 * square + l2 * eta_trace)
            + &(&eta_xx_turned * (2.0 * l2))
            + &(&eta_third * l1);

        // The objective reads `⟨G, a_xxxx⟩` with the weight `ℓ′·η_a`, so `carried` times all the rest
        // of the calibration's fourth trace. `a_xxx` enters along one vector, `turned`.
        let carried = -l1 * observed.a * inverse;
        let turned = gram.dot(
            &(&eta_x * (l2 * observed.a) + &(&observed_along * l1) + &(&calibration_along * carried)),
        );
        // The directions of `(a, x)` along which third derivatives are read: `e_a` for `K`, then the
        // calibration's and the observed index's own.
        let direction = |a: f64, x: &Array1<f64>, scale: f64| -> Vec<f64> {
            std::iter::once(a + scale * a_x.dot(x)).chain(x.iter().map(|x| scale * x)).collect()
        };
        let directions = [
            direction(1.0, &Array1::zeros(r), 0.0),
            direction(carried * a_trace, &turned, -2.0 * inverse),
            direction(l1 * a_trace, &eta_turned, 2.0 * l2),
        ];
        let seed = |entry: usize| OneSeed::<LANES> {
            v: 0.0,
            d: lanes(|l| directions.get(l).map_or(0.0, |direction| direction[entry])),
        };
        let mut moved = self.shifted(&|axis| seed(axis + 1), OneSeed::constant(self.z));
        moved.a += seed(0);
        let (calibration_moves, observed_moves) = (self.calibration(&moved, true), self.observed(&moved));
        let intercept_moves = calibration_moves.pulled(&a_x, |value| value.d[0]) * carried
            + &(observed_moves.pulled(&a_x, |value| value.d[0]) * l1);
        let calibration_moves = calibration_moves.pulled(&a_x, |value| value.d[1]);
        let observed_moves = observed_moves.pulled(&a_x, |value| value.d[2]);

        let weigh = |of_calibration: f64, of_observed: f64| carried * of_calibration + l1 * of_observed;
        let bend = weigh(calibration.aa, observed.aa);
        let through_a = a_xx.dot(&gram.dot(&(intercept_moves * 2.0 + &(&a_xx * bend))));
        let through_eta = eta_xx.dot(&gram.dot(&eta_xx));
        let a_share = weigh(of_calibration.third[0], of_observed.third[0])
            + bend * a_trace
            + 2.0 * l2 * observed_along.dot(&eta_turned)
            - 2.0 * inverse * calibration_along.dot(&turned);
        let eta_share = l3 * square + l2 * eta_trace;
        let beside_eta = &eta_x * (0.5 * (l4 * square + l3 * eta_trace))
            + &(&eta_xx_turned * (2.0 * l3))
            + &(&eta_third * l2);
        let beside_observed = &a_third * l1 + &(a_xx.dot(&eta_turned) * (2.0 * l2));
        let beside_calibration = &a_third * carried - &(a_xx.dot(&turned) * (2.0 * inverse));
        let outer = [
            (&beside_eta, &eta_x),
            (&beside_observed, &observed_along),
            (&beside_calibration, &calibration_along),
        ];
        let nodes = of_calibration.fourth * carried + &(of_observed.fourth * l1);
        let nodes = pulled(&a_x, nodes[[0, 0]], |i| nodes[[0, i + 1]], |i, j| nodes[[i + 1, j + 1]]);
        let fourth = Array2::from_shape_fn((r, r), |(i, j)| {
            let at = [i.min(j), i.max(j)];
            let [i, j] = at;
            let outer: f64 = outer.iter().map(|(p, q)| p[i] * q[j] + q[i] * p[j]).sum();
            outer
                + a_share * a_xx[at]
                + eta_share * eta_xx[at]
                + through_a[[i, j]]
                + through_a[[j, i]]
                + 2.0 * l2 * through_eta[at]
                + nodes[at]
                + calibration_moves[at]
                + observed_moves[at]
        });
        (third, fourth)
    }

    /// `F‴[Γ]` and `F⁗[Γ]` of the calibration.
    fn calibration_traces(&self, gram: &Array2<f64>) -> Traces {
        let mut out = Traces::zeros(self.r);
        let s = self.scale;
        for cell in &self.cells {
            let spans = [&self.score_spans[cell.score], &self.link_spans[cell.link]];
            let nodes = self.nodes[cell.nodes.clone()].iter().map(|&Node { z, t, eta, density }| {
                let first = density * s;
                let second = -first * eta * s;
                let third = first * (eta * eta - 1.0) * s * s;
                let fourth = first * eta * (3.0 - eta * eta) * s * s * s;
                (z, t, [first, second, third, fourth])
            });
            self.add_traces(gram, spans, [&cell.h, &cell.w], nodes, &mut out);
        }
        // `w‴` jumps at a kink.
        for &Kink { z, mass } in &self.kinks {
            let along_u = gram[[0, 0]] + z * (2.0 * gram[[0, 2]] + z * gram[[2, 2]]);
            let term = mass * along_u;
            out.fourth[[0, 0]] += term;
            out.fourth[[0, 2]] += term * z;
            out.fourth[[2, 0]] += term * z;
            out.fourth[[2, 2]] += term * (z * z);
        }
        out.third[1] -= self.marginal[3] * gram[[1, 1]];
        out.fourth[[1, 1]] -= self.marginal[4] * gram[[1, 1]];
        out
    }

    /// `η‴[Γ]` and `η⁗[Γ]` of the observed index.
    fn observed_traces(&self, gram: &Array2<f64>) -> Traces {
        let mut out = Traces::zeros(self.r);
        let [score, link] = &self.observed_spans;
        let [h, w] = [score.combine(self.beta_h), link.combine(self.beta_w)];
        let observed = (self.z, self.z - score.left, [self.scale, 0.0, 0.0, 0.0]);
        self.add_traces(gram, [score, link], [&h, &w], std::iter::once(observed), &mut out);
        out
    }

    /// Adds the traces of `Σ F(η(z))` over points `(z, t, F's first four derivatives)` that share
    /// their spans and the deviations' polynomials there.
    fn add_traces(
        &self,
        gram: &Array2<f64>,
        spans: [&Span<'_>; 2],
        [h, w]: [&[f64; TERMS]; 2],
        points: impl Iterator<Item = (f64, f64, [f64; 4])>,
        out: &mut Traces,
    ) {
        let width = self.r + 1;
        let mut half = vec![[0.0; LOCAL]; width];
        for (half, line) in half.iter_mut().zip(gram.rows()) {
            *half = restrict(spans, line.to_slice().expect("a new matrix is row-major"));
        }
        let mut line = vec![0.0; width];
        let local: [[f64; LOCAL]; LOCAL] = from_fn(|c| {
            for (entry, half) in line.iter_mut().zip(&half) {
                *entry = half[c];
            }
            restrict(spans, &line)
        });

        let mut third = [[0.0; 1]; LOCAL];
        let mut fourth = [[0.0; LOCAL]; LOCAL];
        for (z, t, stack) in points {
            let sigma = power_derivatives(self.a + self.b * z - spans[1].left);
            let frame = Frame { z, t: powers(t), sigma };
            let against = |c: &[f64; TERMS], powers: &[f64; TERMS]| -> f64 {
                c.iter().zip(powers).map(|(c, power)| c * power).sum()
            };
            let slope = 1.0 + against(w, &frame.sigma[1]);
            let jet = IndexJet {
                gradient: [slope, against(h, &frame.t), self.b, 1.0, 0.0, 0.0, 0.0],
                bend: against(w, &frame.sigma[2]),
                twist: against(w, &frame.sigma[3]),
            };
            let gram = frame.gather(&transposed(&frame.gather(&local)));
            let (third_here, fourth_here) = jet.traces(&gram, stack);
            let third_here = frame.spread(&third_here.map(|value| [value]));
            let fourth_here = frame.spread(&transposed(&frame.spread(&fourth_here)));
            for (sum, row) in third.iter_mut().zip(&third_here) {
                add(sum, 1.0, row);
            }
            for (sum, row) in fourth.iter_mut().zip(&fourth_here) {
                add(sum, 1.0, row);
            }
        }

        let third = third.map(|[value]| value);
        lift(spans, &third, out.third.as_slice_mut().expect("a new vector is contiguous"));
        half.fill([0.0; LOCAL]);
        for (c, sums) in fourth.iter().enumerate() {
            line.fill(0.0);
            lift(spans, sums, &mut line);
            for (half, &entry) in half.iter_mut().zip(&line) {
                half[c] = entry;
            }
        }
        for (half, mut line) in half.iter().zip(out.fourth.rows_mut()) {
            lift(spans, half, line.as_slice_mut().expect("a new matrix is row-major"));
        }
    }
}
