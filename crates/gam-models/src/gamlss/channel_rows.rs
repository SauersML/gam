//! Derivatives of a likelihood whose row `i` sees the coefficients only through
//! `K` primaries that are linear in them, `η = X β`. Most families have a design for each,
//! `η_c = X_c[i]·β_c`. Where a design moves several primaries or several designs add up at
//! one ([`Channels`]), `X` stands for the row's whole Jacobian.
//!
//! A family supplies the row's gradient `g`, Hessian `H` and contracted third and
//! fourth derivatives `T[·]`, `F[·,·]` in its primaries. Along coefficient
//! directions `u`, `v`, with `w = X u` and `w̃ = X v`,
//!
//! ```text
//! s = Xᵀ g,   H = Xᵀ H X,   D_u H = Xᵀ T[w] X,   D_v D_u H = Xᵀ F[w, w̃] X.
//! ```
//!
//! Along ψ the first designs move and the others stand still. With
//! `X_a = ∂X/∂ψ_a` and `z_a = X_a β` the chain rule is
//!
//! ```text
//! V_a      = g·z_a
//! s_a      = X_aᵀ g + Xᵀ H z_a
//! H_a      = sym(X_aᵀ H X) + Xᵀ T[z_a] X
//! V_ab     = g·z_ab + z_aᵀ H z_b
//! s_ab     = X_abᵀ g + X_aᵀ H z_b + X_bᵀ H z_a + Xᵀ (T[z_a] z_b + H z_ab)
//! H_ab     = sym(X_abᵀ H X + X_aᵀ H X_b + X_aᵀ T[z_b] X + X_bᵀ T[z_a] X)
//!            + Xᵀ (F[z_a, z_b] + T[z_ab]) X
//! D_u H_a  = sym(X_aᵀ T[w] X) + Xᵀ (F[z_a, w] + T[X_a u]) X
//! ```
//!
//! where `sym(A) = A + Aᵀ`. A family whose Jeffreys information is `H` needs one
//! order more, and with it the row's fifth derivative `P[·,·,·]`:
//!
//! ```text
//! D_v D_u H_a = sym(X_aᵀ F[w, w̃] X) + Xᵀ (P[z_a, w, w̃] + F[X_a u, w̃] + F[X_a v, w]) X
//! D_u H_ab    = sym(X_abᵀ T[w] X + X_aᵀ T[w] X_b
//!                   + X_aᵀ (F[z_b, w] + T[X_b u]) X + X_bᵀ (F[z_a, w] + T[X_a u]) X)
//!               + Xᵀ (P[z_a, z_b, w] + F[X_a u, z_b] + F[X_b u, z_a] + F[z_ab, w] + T[X_ab u]) X
//! ```
//!
//! A monotone wiggle fits the same form. At one row its coefficients move the
//! index by a function of `q0`, and the Taylor coefficients of that function at
//! the row's own `q0` are channels with designs `B, B', B'', …`, which all read
//! the wiggle's coefficients.
//!
//! The walks over the rows read a row through [`RowLoss`], and every [`ChannelRow`] is one.

use super::*;
use gam_linalg::faer_ndarray::fast_atb;
use gam_linalg::pairwise_reduce::pairwise_sum;
use ndarray::{Array3, CowArray, Ix2};
use smallvec::{SmallVec, smallvec};
use std::borrow::Borrow;
use std::ops::Range;

/// One row's likelihood derivatives in its `K` channel values.
pub(crate) trait ChannelRow<const K: usize> {
    /// How many derivatives in `q0` channel `c` asks for before it counts: `d`
    /// for the wiggle's `d`th Taylor coefficient, `−1` for a channel that moves
    /// `q0` and so supplies one, else `0`. Entry `(c, d)` of a `k`th directional
    /// derivative of the Hessian vanishes when the two sum to more than `k`. The
    /// default rules no entry out.
    const TAYLOR_ORDER: [i32; K] = [0; K];

    fn gradient_hessian(&self) -> ([f64; K], [[f64; K]; K]);
    fn third(&self, z: &[f64; K]) -> [[f64; K]; K];
    fn fourth(&self, z: &[f64; K], w: &[f64; K]) -> [[f64; K]; K];

    /// What the matrices take from the row in place of `H`, `T[z]` or `F[z, w]`, by the number of
    /// directions in `along`; the score keeps those. `None` unless the matrices are of
    /// [`CustomFamily::criterion_curvature_family`].
    fn straight(&self, along: &[&[f64; K]]) -> Option<[[f64; K]; K]> {
        assert!(along.len() <= 2, "a row's curvature has two derivatives");
        None
    }

    /// The fifth derivative along three directions, which only the rows of a
    /// family with that many [`ChannelRowFamily::DIRECTIONS`] have.
    fn fifth(&self, along: [&[f64; K]; 3]) -> Result<[[f64; K]; K], String> {
        Err(format!("the row has no Hessian derivative along {} directions", along.len()))
    }
}

/// One row's loss as a walk over the rows reads it. A row whose loss is an integral, and whose
/// derivatives can be out of reach, says so here.
pub(crate) trait RowLoss<const K: usize> {
    /// [`ChannelRow::TAYLOR_ORDER`].
    const ORDERS: [i32; K] = [0; K];

    fn gradient(&self) -> Result<[f64; K], String>;

    /// What the matrices take from the row: the Hessian, or its derivative along each of `along`,
    /// three at most.
    fn curvature(&self, along: &[&[f64; K]]) -> Result<[[f64; K]; K], String>;
}

impl<const K: usize, R: ChannelRow<K>> RowLoss<K> for R {
    const ORDERS: [i32; K] = R::TAYLOR_ORDER;

    #[inline(always)]
    fn gradient(&self) -> Result<[f64; K], String> {
        Ok(self.gradient_hessian().0)
    }

    #[inline(always)]
    fn curvature(&self, along: &[&[f64; K]]) -> Result<[[f64; K]; K], String> {
        match *along {
            [] => Ok(self.straight(&[]).unwrap_or_else(|| self.gradient_hessian().1)),
            [z] => Ok(self.straight(&[z]).unwrap_or_else(|| self.third(z))),
            [z, w] => Ok(self.straight(&[z, w]).unwrap_or_else(|| self.fourth(z, w))),
            [z, w, v] => self.fifth([z, w, v]),
            _ => Err(format!("a row has no derivative along {} directions", along.len())),
        }
    }
}

/// The primaries of a row that one design moves.
pub(crate) type Moved = SmallVec<[usize; 2]>;

/// The designs through which the coefficients move the primaries of the rows, one channel each:
/// the coefficients that it reads and the primaries that it moves. Several designs may add up at
/// one primary, and a primary without a design stands still. All operators over these channels
/// share the designs' identities, so they share one pair-gram table per projection factor (#2940).
pub(crate) struct Channels {
    designs: Vec<SharedDesign>,
    ranges: Vec<Range<usize>>,
    moved: Vec<Moved>,
}

impl Channels {
    /// Each of `blocks` reads its own coefficients, all of `wiggle` the block
    /// after them.
    pub(crate) fn new(blocks: &[SharedDesign], wiggle: &[Arc<Array2<f64>>]) -> Self {
        let mut end = 0;
        let mut channels = Vec::with_capacity(blocks.len() + wiggle.len());
        for design in blocks {
            channels.push((end, design.clone()));
            end += design.matrix().ncols();
        }
        channels.extend(wiggle.iter().map(|design| (end, SharedDesign::new(design.clone()))));
        Self::reading(channels)
    }

    /// Each channel reads the coefficients from its start on and moves the primary at its own
    /// place.
    pub(crate) fn reading(channels: impl IntoIterator<Item = (usize, SharedDesign)>) -> Self {
        let channels = channels.into_iter().enumerate();
        Self::moving(channels.map(|(c, (start, design))| (start, design, smallvec![c])))
    }

    /// Each channel reads the coefficients from its start on and moves the primaries named beside
    /// it. The starts do not decrease, and several channels may read one block.
    pub(crate) fn moving(
        channels: impl IntoIterator<Item = (usize, SharedDesign, Moved)>,
    ) -> Self {
        let mut all = Self { designs: Vec::new(), ranges: Vec::new(), moved: Vec::new() };
        for (start, design, moved) in channels {
            all.ranges.push(start..start + design.matrix().ncols());
            all.designs.push(design);
            all.moved.push(moved);
        }
        all
    }

    pub(crate) fn coefficient_count(&self) -> usize {
        self.ranges.iter().map(|range| range.end).max().unwrap_or(0)
    }

    /// Refuses a direction that is not as long as the coefficients the channels read.
    fn reads(&self, coefficients: usize) -> Result<(), String> {
        let total = self.coefficient_count();
        if coefficients == total {
            return Ok(());
        }
        Err(GamlssError::DimensionMismatch {
            reason: format!("a direction has {coefficients} coefficients, the channels read {total}"),
        }
        .into())
    }

    /// `X_c u` for every channel.
    fn along(&self, u: &Array1<f64>) -> Result<Vec<Array1<f64>>, String> {
        self.reads(u.len())?;
        let channels = self.designs.iter().zip(&self.ranges);
        Ok(channels.map(|(design, range)| design.times(u.slice(s![range.clone()]))).collect())
    }

    /// `X_c u` for every channel, one column for each `u` of `directions`.
    fn along_each(&self, directions: &[&Array1<f64>]) -> Result<Vec<Array2<f64>>, String> {
        let mut columns = Array2::<f64>::zeros((self.coefficient_count(), directions.len()));
        for (mut column, u) in columns.columns_mut().into_iter().zip(directions) {
            self.reads(u.len())?;
            column.assign(u);
        }
        let channels = self.designs.iter().zip(&self.ranges);
        Ok(channels
            .map(|(design, range)| design.times_each(columns.slice(s![range.clone(), ..])))
            .collect())
    }

    /// The rows `rows` of every design.
    fn design_rows(&self, rows: &Range<usize>) -> Vec<CowArray<'_, f64, Ix2>> {
        self.designs.iter().map(|design| design.rows(rows.clone())).collect()
    }

    /// `X_c F` for every channel, on the rows that `designs` holds.
    fn on_rows(&self, designs: &[CowArray<'_, f64, Ix2>], factor: &Array2<f64>) -> Vec<Array2<f64>> {
        let channels = designs.iter().zip(&self.ranges);
        channels
            .map(|(design, range)| fast_ab(design, &factor.slice(s![range.clone(), ..])))
            .collect()
    }

    /// `J F` for every primary, on the rows that `designs` holds.
    fn at_primaries(
        &self,
        designs: &[CowArray<'_, f64, Ix2>],
        factor: &Array2<f64>,
    ) -> Vec<Array2<f64>> {
        let parts = self.on_rows(designs, factor);
        if self.moved.iter().enumerate().all(|(c, moved)| moved.as_slice() == [c]) {
            return parts;
        }
        let count = self.moved.iter().flatten().max().map_or(0, |&last| last + 1);
        let still = Array2::<f64>::zeros((designs[0].nrows(), factor.ncols()));
        let mut primaries = vec![still; count];
        for (part, moved) in parts.iter().zip(&self.moved) {
            for &a in moved {
                primaries[a] += part;
            }
        }
        primaries
    }

    /// A row's step over its primaries, where `parts` are the values of the first channels.
    fn at<const K: usize>(&self, parts: &[impl Borrow<Array1<f64>>], row: usize) -> [f64; K] {
        self.step_of(parts.iter().map(|part| {
            let part: &Array1<f64> = part.borrow();
            part[row]
        }))
    }

    /// A row's step along direction `u` of [`Channels::along_each`].
    fn at_direction<const K: usize>(
        &self,
        parts: &[Array2<f64>],
        row: usize,
        u: usize,
    ) -> [f64; K] {
        self.step_of(parts.iter().map(|part| part[[row, u]]))
    }

    fn step_of<const K: usize>(&self, parts: impl Iterator<Item = f64>) -> [f64; K] {
        let mut step = [0.0; K];
        for (part, moved) in parts.zip(&self.moved) {
            for &a in moved {
                step[a] += part;
            }
        }
        step
    }

    /// The step of the primaries when channel `c` moves by one.
    fn unit_step<const K: usize>(&self, c: usize) -> [f64; K] {
        std::array::from_fn(|a| if self.moved[c].contains(&a) { 1.0 } else { 0.0 })
    }

    /// The part of a row's gradient that reaches the coefficients through channel `c`.
    fn through<const K: usize>(&self, c: usize, gradient: &[f64; K]) -> f64 {
        self.moved[c].iter().map(|&a| gradient[a]).sum()
    }

    /// The part of a row's Hessian that reaches them through the channels `c` and `d`.
    fn through_both<const K: usize>(&self, c: usize, d: usize, hessian: &[[f64; K]; K]) -> f64 {
        self.moved[c].iter().map(|&a| self.through(d, &hessian[a])).sum()
    }
}

/// Primary `a` moves by one, the others stand still.
fn unit<const K: usize>(a: usize) -> [f64; K] {
    std::array::from_fn(|b| if a == b { 1.0 } else { 0.0 })
}

/// The pairs of `places` that are `live`, the first never behind the second.
fn pairs_of(places: &[usize], live: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize)> {
    let from = |(at, &c): (usize, &usize)| places[at..].iter().map(move |&d| (c, d));
    places.iter().enumerate().flat_map(from).filter(|&(c, d)| live(c, d)).collect()
}

/// The place of `direction` in `known`, where it is added if it is new.
fn place<'a>(known: &mut Vec<&'a Array1<f64>>, direction: &'a Array1<f64>) -> usize {
    known.iter().position(|&seen| seen == direction).unwrap_or_else(|| {
        known.push(direction);
        known.len() - 1
    })
}

/// The derivative of the first designs along one ψ, and that derivative applied
/// to the current coefficients.
pub(crate) struct Motion {
    designs: Vec<PsiDesignMap>,
    values: Vec<Array1<f64>>,
}

impl Motion {
    /// `designs[c]` moves the design of channel `c`, which reads `coefficients[c]`.
    pub(crate) fn new<'a>(
        designs: Vec<PsiDesignMap>,
        coefficients: impl IntoIterator<Item = ArrayView1<'a, f64>>,
    ) -> Result<Self, String> {
        let values = applied(&designs, coefficients)?;
        Ok(Self { designs, values })
    }

    /// `X_a u`.
    fn along(&self, channels: &Channels, u: &Array1<f64>) -> Result<Vec<Array1<f64>>, String> {
        let ranges = channels.ranges.iter();
        applied(&self.designs, ranges.map(|range| u.slice(s![range.clone()])))
    }
}

fn applied<'a>(
    designs: &[PsiDesignMap],
    coefficients: impl IntoIterator<Item = ArrayView1<'a, f64>>,
) -> Result<Vec<Array1<f64>>, String> {
    designs
        .iter()
        .zip(coefficients)
        .map(|(map, coefficients)| map.forward_mul(coefficients))
        .collect::<Result<_, _>>()
        .map_err(|error| error.to_string())
}

/// What one row adds to the value, the score and the Hessian. Design factor 0
/// is `X`; factor `m + 1` is the design derivative of motion `m`.
struct RowTerms<const K: usize, const F: usize, const P: usize> {
    value: f64,
    score: [[f64; K]; F],
    /// Weights of the factor pairs named alongside the rows.
    curvature: [[[f64; K]; K]; P],
}

impl<const K: usize, const F: usize, const P: usize> RowTerms<K, F, P> {
    fn entries(&self) -> impl Iterator<Item = &f64> {
        std::iter::once(&self.value)
            .chain(self.score.iter().flatten())
            .chain(self.curvature.iter().flatten().flatten())
    }
}

/// The pair `(X, X)`. Its weights are symmetric, every other pair is
/// symmetrized by the assembly.
const FIXED_PAIR: (usize, usize) = (0, 0);

fn times<const K: usize>(matrix: &[[f64; K]; K], vector: &[f64; K]) -> [f64; K] {
    std::array::from_fn(|c| dot(&matrix[c], vector))
}

pub(crate) fn dot<const K: usize>(left: &[f64; K], right: &[f64; K]) -> f64 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

fn sum<const K: usize, const N: usize>(terms: [[[f64; K]; K]; N]) -> [[f64; K]; K] {
    std::array::from_fn(|c| std::array::from_fn(|d| terms.iter().map(|term| term[c][d]).sum()))
}

fn finite(row: usize, value: f64) -> Result<f64, GamlssError> {
    if value.is_finite() {
        return Ok(value);
    }
    Err(GamlssError::NumericalFailure {
        reason: format!("likelihood derivative of row {row} is not finite"),
    })
}

/// The terms of `rows`, all of them finite.
fn finite_rows<const K: usize, const F: usize, const P: usize>(
    rows: Range<usize>,
    row_terms: &(impl Fn(usize) -> Result<RowTerms<K, F, P>, String> + Sync),
) -> Result<Vec<RowTerms<K, F, P>>, String> {
    rows.into_par_iter()
        .map(|row| {
            let terms = row_terms(row)?;
            for entry in terms.entries() {
                finite(row, *entry)?;
            }
            Ok(terms)
        })
        .collect()
}

/// Rows to hold at once when each takes `entries` numbers.
fn chunk_rows(entries: usize) -> usize {
    gam_runtime::resource::rows_for_target_bytes(
        gam_runtime::resource::ResourcePolicy::default_library().row_chunk_target_bytes,
        entries.max(1),
    )
}

/// Sum the rows into `(value, score, Hessian)`. The values are added up in pairs, so their sum
/// depends on nothing but them.
///
/// For every left factor the weighted right factors are added up row by row
/// before one matrix product is taken, and only half of the symmetric Hessian
/// is accumulated: the result is that half plus its transpose.
fn assemble<const K: usize, const F: usize, const P: usize>(
    channels: &Channels,
    motions: &[&Motion],
    pairs: [(usize, usize); P],
    row_terms: impl Fn(usize) -> Result<RowTerms<K, F, P>, String> + Sync,
) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
    let n = channels.designs[0].matrix().nrows();
    let total = channels.coefficient_count();
    let chunk = chunk_rows(F * total);
    let mut values = Vec::with_capacity(n);
    let mut score = Array1::<f64>::zeros(total);
    let mut half = Array2::<f64>::zeros((total, total));
    for start in (0..n).step_by(chunk) {
        let rows = start..(start + chunk).min(n);
        let terms = finite_rows(rows.clone(), &row_terms)?;
        values.extend(terms.iter().map(|row| row.value));
        let mut factors: Vec<Vec<Option<CowArray<'_, f64, Ix2>>>> = Vec::with_capacity(F);
        factors.push(channels.design_rows(&rows).into_iter().map(Some).collect());
        for motion in motions {
            let mut moved: Vec<Option<CowArray<'_, f64, Ix2>>> =
                channels.designs.iter().map(|_| None).collect();
            for (slot, map) in moved.iter_mut().zip(&motion.designs) {
                *slot = match map {
                    PsiDesignMap::Zero { .. } => None,
                    PsiDesignMap::Dense { matrix } => {
                        Some(matrix.slice(s![rows.clone(), ..]).into())
                    }
                    PsiDesignMap::First { .. } | PsiDesignMap::Second { .. } => Some(
                        map.row_chunk(rows.clone())
                            .map_err(|error| error.to_string())?
                            .into(),
                    ),
                };
            }
            factors.push(moved);
        }
        for (f, factor) in factors.iter().enumerate() {
            for (c, left) in factor.iter().enumerate() {
                let Some(left) = left else { continue };
                let range = channels.ranges[c].clone();
                let coefficients: Array1<f64> =
                    terms.iter().map(|row| channels.through(c, &row.score[f])).collect();
                if coefficients.iter().any(|&coefficient| coefficient != 0.0) {
                    let mut score_c = score.slice_mut(s![range.clone()]);
                    score_c += &fast_atv(left, &coefficients);
                }

                if pairs.iter().all(|pair| pair.0 != f) {
                    continue;
                }
                // Only the fixed pair has `X` on the left, and of it only the
                // part from the diagonal block on.
                let first = if f == 0 { range.start } else { 0 };
                let mut right = Array2::<f64>::zeros((terms.len(), total - first));
                let used = right
                    .axis_iter_mut(Axis(0))
                    .into_par_iter()
                    .zip(&terms)
                    .enumerate()
                    .map(|(i, (mut out, row))| {
                        let mut used = false;
                        for (&pair, weights) in pairs.iter().zip(&row.curvature) {
                            if pair.0 != f {
                                continue;
                            }
                            for (d, design) in factors[pair.1].iter().enumerate() {
                                let Some(design) = design else { continue };
                                let weight = match (pair == FIXED_PAIR, d.cmp(&c)) {
                                    (true, std::cmp::Ordering::Less) => 0.0,
                                    (true, std::cmp::Ordering::Equal) => {
                                        0.5 * channels.through_both(c, d, weights)
                                    }
                                    _ => channels.through_both(c, d, weights),
                                };
                                if weight != 0.0 {
                                    let columns = &channels.ranges[d];
                                    out.slice_mut(s![columns.start - first..columns.end - first])
                                        .scaled_add(weight, &design.row(i));
                                    used = true;
                                }
                            }
                        }
                        used
                    })
                    .reduce(|| false, |a, b| a | b);
                if used {
                    let mut half_c = half.slice_mut(s![range, first..]);
                    half_c += &fast_atb(left, &right);
                }
            }
        }
    }
    let hessian = &half + &half.t();
    Ok((pairwise_sum(&values), score, hessian))
}

/// `V_a`, `s_a` and `H_a`. A design that moves through an implicit operator
/// gets `H_a` as an operator too, so its derivative is never formed as a matrix.
pub(crate) fn first_order<const K: usize, R: ChannelRow<K> + Sync>(
    channels: &Channels,
    a: &Motion,
    rows: &[R],
) -> Result<gam_problem::ExactNewtonJointPsiTerms, String> {
    const PAIRS: [(usize, usize); 2] = [FIXED_PAIR, (1, 0)];
    let row_terms = |i: usize| {
        let row = &rows[i];
        let (gradient, hessian) = row.gradient_hessian();
        let z = channels.at(&a.values, i);
        Ok(RowTerms::<K, 2, 2> {
            value: dot(&gradient, &z),
            score: [times(&hessian, &z), gradient],
            curvature: [row.curvature(&[&z])?, row.straight(&[]).unwrap_or(hessian)],
        })
    };
    let implicit = a
        .designs
        .iter()
        .any(|map| matches!(map, PsiDesignMap::First { .. }));
    if !implicit {
        let (objective_psi, score_psi, hessian_psi) =
            assemble(channels, &[a], PAIRS, row_terms)?;
        return Ok(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        });
    }

    let n = channels.designs[0].matrix().nrows();
    let total = channels.coefficient_count();
    let count = channels.designs.len();
    let chunk = chunk_rows(size_of::<RowTerms<K, 2, 2>>() / size_of::<f64>());
    let mut objective_psi = 0.0;
    let mut scores = [(); 2].map(|()| vec![Array1::<f64>::zeros(n); count]);
    // The operator keeps the columns that are not zero, so only those are allocated.
    let mut curvatures = [(); 2].map(|()| vec![None::<Array1<f64>>; count * count]);
    for start in (0..n).step_by(chunk) {
        let rows = start..(start + chunk).min(n);
        let terms = finite_rows(rows.clone(), &row_terms)?;
        objective_psi += terms.iter().map(|row| row.value).sum::<f64>();
        let write = |column: &mut Array1<f64>, entry: &dyn Fn(&RowTerms<K, 2, 2>) -> f64| {
            for (slot, row) in column.slice_mut(s![rows.clone()]).iter_mut().zip(&terms) {
                *slot = entry(row);
            }
        };
        for factor in 0..2 {
            for c in 0..count {
                write(&mut scores[factor][c], &|row| channels.through(c, &row.score[factor]));
                for d in 0..count {
                    let entry = |row: &RowTerms<K, 2, 2>| {
                        channels.through_both(c, d, &row.curvature[factor])
                    };
                    if terms.iter().any(|row| entry(row) != 0.0) {
                        let column = &mut curvatures[factor][c * count + d];
                        write(column.get_or_insert_with(|| Array1::zeros(n)), &entry);
                    }
                }
            }
        }
    }
    let mut score_psi = Array1::<f64>::zeros(total);
    let mut operator_channels = Vec::with_capacity(K);
    let mut contributions = Vec::new();
    for c in 0..count {
        let range = channels.ranges[c].clone();
        let mut score_c = score_psi.slice_mut(s![range.clone()]);
        score_c += &channels.designs[c].transpose_times(&scores[0][c]);
        let action = match a.designs.get(c) {
            Some(map) => {
                score_c += &map
                    .as_linear_map_ref()
                    .transpose_mul(scores[1][c].view());
                match map {
                    PsiDesignMap::First { action } => Some(action.clone()),
                    PsiDesignMap::Zero { .. } => None,
                    PsiDesignMap::Dense { .. } | PsiDesignMap::Second { .. } => {
                        return Err(GamlssError::UnsupportedConfiguration {
                            reason: "one ψ moves an implicit and a dense design".to_string(),
                        }
                        .into());
                    }
                }
            }
            None => None,
        };
        operator_channels.push(CustomFamilyJointDesignChannel::new(
            range,
            channels.designs[c].matrix(),
            action,
        ));
        for d in 0..count {
            let [drift, fixed] = [0, 1].map(|factor| curvatures[factor][c * count + d].take());
            if drift.is_some() || fixed.is_some() {
                let [fixed, drift] =
                    [fixed, drift].map(|column| column.unwrap_or_else(|| Array1::zeros(n)));
                contributions.push(CustomFamilyJointDesignPairContribution::new(
                    c, d, fixed, drift,
                ));
            }
        }
    }
    Ok(gam_problem::ExactNewtonJointPsiTerms {
        objective_psi,
        score_psi,
        hessian_psi: Array2::zeros((0, 0)),
        hessian_psi_operator: Some(Arc::new(CustomFamilyJointPsiOperator::new(
            total,
            operator_channels,
            contributions,
        ))),
    })
}

/// The factor pairs of the terms along `a` and `b`, whose motions are 1 and 2
/// and whose joint motion is 3.
const SECOND_ORDER_PAIRS: [(usize, usize); 5] = [FIXED_PAIR, (1, 0), (2, 0), (1, 2), (3, 0)];

/// `V_ab`, `s_ab` and `H_ab`.
pub(crate) fn second_order<const K: usize, R: ChannelRow<K> + Sync>(
    channels: &Channels,
    a: &Motion,
    b: &Motion,
    ab: &Motion,
    rows: &[R],
) -> Result<ExactNewtonJointPsiSecondOrderTerms, String> {
    let (objective_psi_psi, score_psi_psi, hessian_psi_psi) =
        assemble(channels, &[a, b, ab], SECOND_ORDER_PAIRS, |i| {
            let row = &rows[i];
            let (gradient, hessian) = row.gradient_hessian();
            let [z_a, z_b, z_ab] = [a, b, ab].map(|motion| channels.at(&motion.values, i));
            let third_a = row.third(&z_a);
            let fixed = row.straight(&[]).unwrap_or(hessian);
            let hessian_b = times(&hessian, &z_b);
            let along_both = times(&third_a, &z_b);
            let hessian_ab = times(&hessian, &z_ab);
            Ok(RowTerms::<K, 4, 5> {
                value: dot(&gradient, &z_ab) + dot(&z_a, &hessian_b),
                score: [
                    std::array::from_fn(|c| along_both[c] + hessian_ab[c]),
                    hessian_b,
                    times(&hessian, &z_a),
                    gradient,
                ],
                curvature: [
                    sum([row.curvature(&[&z_a, &z_b])?, row.curvature(&[&z_ab])?]),
                    row.curvature(&[&z_b])?,
                    row.straight(&[&z_a]).unwrap_or(third_a),
                    fixed,
                    fixed,
                ],
            })
        })?;
    Ok(ExactNewtonJointPsiSecondOrderTerms {
        objective_psi_psi,
        score_psi_psi,
        hessian_psi_psi,
        hessian_psi_psi_operator: None,
    })
}

/// `D_u H_a`, the change of `H_a` as the coefficients move along `u`.
pub(crate) fn hessian_drift<const K: usize, R: ChannelRow<K> + Sync>(
    channels: &Channels,
    a: &Motion,
    u: &Array1<f64>,
    rows: &[R],
) -> Result<Array2<f64>, String> {
    let w = channels.along(u)?;
    let moved = a.along(channels, u)?;
    let (_, _, hessian) = assemble(channels, &[a], [FIXED_PAIR, (1, 0)], |i| {
        let row = &rows[i];
        let w_i = channels.at(&w, i);
        Ok(RowTerms::<K, 2, 2> {
            value: 0.0,
            score: [[0.0; K]; 2],
            curvature: [
                sum([
                    row.curvature(&[&channels.at(&a.values, i), &w_i])?,
                    row.curvature(&[&channels.at(&moved, i)])?,
                ]),
                row.curvature(&[&w_i])?,
            ],
        })
    })?;
    Ok(hessian)
}

/// `D_v D_u H_a`.
pub(crate) fn hessian_second_drift<const K: usize, R: ChannelRow<K> + Sync>(
    channels: &Channels,
    a: &Motion,
    u: &Array1<f64>,
    v: &Array1<f64>,
    rows: &[R],
) -> Result<Array2<f64>, String> {
    let (along_u, along_v) = (channels.along(u)?, channels.along(v)?);
    let (moved_u, moved_v) = (a.along(channels, u)?, a.along(channels, v)?);
    let (_, _, hessian) = assemble(channels, &[a], [FIXED_PAIR, (1, 0)], |i| {
        let row = &rows[i];
        let [z, w_u, w_v, m_u, m_v] =
            [&a.values, &along_u, &along_v, &moved_u, &moved_v].map(|values| channels.at(values, i));
        Ok(RowTerms::<K, 2, 2> {
            value: 0.0,
            score: [[0.0; K]; 2],
            curvature: [
                sum([
                    row.fifth([&z, &w_u, &w_v])?,
                    row.fourth(&m_u, &w_v),
                    row.fourth(&m_v, &w_u),
                ]),
                row.fourth(&w_u, &w_v),
            ],
        })
    })?;
    Ok(hessian)
}

/// `D_u H_ab`.
pub(crate) fn second_order_drift<const K: usize, R: ChannelRow<K> + Sync>(
    channels: &Channels,
    [a, b, ab]: [&Motion; 3],
    u: &Array1<f64>,
    rows: &[R],
) -> Result<Array2<f64>, String> {
    let w = channels.along(u)?;
    let moved_a = a.along(channels, u)?;
    let moved_b = b.along(channels, u)?;
    let moved_ab = ab.along(channels, u)?;
    let (_, _, hessian) =
        assemble(channels, &[a, b, ab], SECOND_ORDER_PAIRS, |i| {
            let row = &rows[i];
            let [w, z_a, z_b, z_ab] =
                [&w, &a.values, &b.values, &ab.values].map(|values| channels.at(values, i));
            let [m_a, m_b, m_ab] =
                [&moved_a, &moved_b, &moved_ab].map(|values| channels.at(values, i));
            let third = row.third(&w);
            Ok(RowTerms::<K, 4, 5> {
                value: 0.0,
                score: [[0.0; K]; 4],
                curvature: [
                    sum([
                        row.fifth([&z_a, &z_b, &w])?,
                        row.fourth(&m_a, &z_b),
                        row.fourth(&m_b, &z_a),
                        row.fourth(&z_ab, &w),
                        row.third(&m_ab),
                    ]),
                    sum([row.fourth(&z_b, &w), row.third(&m_b)]),
                    sum([row.fourth(&z_a, &w), row.third(&m_a)]),
                    third,
                    third,
                ],
            })
        })?;
    Ok(hessian)
}

impl Channels {
    /// `(V, s, H)` of the rows whose value, gradient and Hessian `row` gives.
    pub(crate) fn sums<const K: usize>(
        &self,
        row: impl Fn(usize) -> Result<(f64, [f64; K], [[f64; K]; K]), String> + Sync,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        assemble(self, &[], [FIXED_PAIR], |i| {
            let (value, gradient, hessian) = row(i)?;
            Ok(RowTerms::<K, 1, 1> { value, score: [gradient], curvature: [hessian] })
        })
    }

    /// `s`.
    pub(crate) fn gradient<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        rows: &[R],
    ) -> Result<Array1<f64>, String> {
        let scores = rows.par_iter().map(|row| row.gradient());
        let scores = scores.collect::<Result<Vec<[f64; K]>, String>>()?;
        let mut gradient = Array1::<f64>::zeros(self.coefficient_count());
        for (c, (design, range)) in self.designs.iter().zip(&self.ranges).enumerate() {
            let scores = scores.iter().map(|score| self.through(c, score)).enumerate();
            let scores = scores.map(|(i, score)| finite(i, score));
            let scores = scores.collect::<Result<Array1<f64>, GamlssError>>()?;
            let mut gradient_c = gradient.slice_mut(s![range.clone()]);
            gradient_c += &design.transpose_times(&scores);
        }
        Ok(gradient)
    }

    /// The most additions behind one coordinate of [`Self::gradient`].
    fn gradient_depth(&self, rows: usize) -> usize {
        let depth = |design: &SharedDesign| match design.matrix().as_dense_ref() {
            Some(dense) if dense.is_standard_layout() => {
                gam_linalg::faer_ndarray::transpose_product_depth(rows)
            }
            _ => rows,
        };
        self.designs.iter().map(depth).max().unwrap_or(0) + self.designs.len()
    }

    /// The sizes of the terms whose sum `s` vanishes at a mode: `Σᵢ |X_ij g_i|` for every
    /// coefficient `j`.
    pub(crate) fn gradient_accumulation<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        rows: &[R],
    ) -> Result<gam_linalg::roundoff::GradientAccumulation, String> {
        Ok(gam_linalg::roundoff::GradientAccumulation {
            accumulation_depth: self.gradient_depth(rows.len()),
            absolute_sums: self.score_term_sums(rows)?,
        })
    }

    /// `Σᵢ |X_ij g_i|` for every coefficient `j`.
    fn score_term_sums<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        rows: &[R],
    ) -> Result<Array1<f64>, String> {
        let scores = rows.par_iter().map(|row| row.gradient());
        let scores = scores.collect::<Result<Vec<[f64; K]>, String>>()?;
        let mut sums = Array1::<f64>::zeros(self.coefficient_count());
        for start in (0..rows.len()).step_by(chunk_rows(self.coefficient_count())) {
            let chunk = start..(start + chunk_rows(self.coefficient_count())).min(rows.len());
            for (c, design) in self.design_rows(&chunk).iter().enumerate() {
                let scores = scores[chunk.clone()].iter().map(|score| score.map(f64::abs));
                let sizes: Array1<f64> = scores.map(|score| self.through(c, &score)).collect();
                let mut sums_c = sums.slice_mut(s![self.ranges[c].clone()]);
                sums_c += &fast_atv(&design.mapv(f64::abs), &sizes);
            }
        }
        Ok(sums)
    }

    /// The channels that read coefficients.
    fn reading_channels(&self) -> Vec<usize> {
        (0..self.designs.len()).filter(|&c| !self.ranges[c].is_empty()).collect()
    }

    /// The primaries that these channels move.
    fn moving_primaries(&self) -> Vec<usize> {
        let mut primaries: Vec<usize> = Vec::new();
        for c in self.reading_channels() {
            primaries.extend(&self.moved[c]);
        }
        primaries.sort_unstable();
        primaries.dedup();
        primaries
    }

    /// The pairs of these primaries in which a derivative of the Hessian of rows `R` along
    /// `directions` directions has an entry.
    fn primary_pairs<const K: usize, R: RowLoss<K>>(&self, directions: i32) -> Vec<(usize, usize)> {
        pairs_of(&self.moving_primaries(), |a, b| R::ORDERS[a] + R::ORDERS[b] <= directions)
    }

    /// The pairs of channels through which such an entry reaches the coefficients.
    fn channel_pairs<const K: usize, R: RowLoss<K>>(&self, directions: i32) -> Vec<(usize, usize)> {
        let live = |a: usize, b: usize| R::ORDERS[a] + R::ORDERS[b] <= directions;
        pairs_of(&self.reading_channels(), |c, d| {
            self.moved[c].iter().any(|&a| self.moved[d].iter().any(|&b| live(a, b)))
        })
    }

    /// `Xᵀ M X`, where `M` is a derivative of the Hessian of rows `R` along
    /// `directions` directions.
    fn congruence<const K: usize, R: RowLoss<K>>(
        &self,
        directions: i32,
        weights: impl Fn(usize) -> Result<[[f64; K]; K], String> + Sync,
    ) -> Result<RowCoeffOperator, String> {
        let pairs = self.channel_pairs::<K, R>(directions);
        let used = pairs.iter().map(|&(_, d)| d + 1).max().unwrap_or(0);
        let channels = self.ranges.iter().cloned().zip(self.designs.iter().cloned());
        let n = self.designs[0].matrix().nrows();
        let mut coefficients = Array2::<f64>::zeros((n, pairs.len()));
        coefficients
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .try_for_each(|(i, mut out)| {
                let weights = weights(i)?;
                for (slot, &(c, d)) in out.iter_mut().zip(&pairs) {
                    *slot = finite(i, self.through_both(c, d, &weights))?;
                }
                Ok::<_, String>(())
            })?;
        let coefficients = coefficients.columns().into_iter().map(|c| c.to_owned());
        let pairs = pairs.into_iter().zip(coefficients);
        Ok(RowCoeffOperator::new(
            self.coefficient_count(),
            channels.take(used).collect(),
            pairs.map(|((c, d), weights)| (c, d, weights)).collect(),
            n,
        ))
    }

    /// `H`.
    pub(crate) fn hessian<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        rows: &[R],
    ) -> Result<RowCoeffOperator, String> {
        self.congruence::<K, R>(0, |i| rows[i].curvature(&[]))
    }

    /// `D_u H` for every `u` of `directions`.
    pub(crate) fn hessians_along<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        directions: &[Array1<f64>],
        rows: &[R],
    ) -> Result<Vec<RowCoeffOperator>, String> {
        let moved = self.along_each(&directions.iter().collect::<Vec<_>>())?;
        let operator = |u: usize| {
            self.congruence::<K, R>(1, |i| {
                rows[i].curvature(&[&self.at_direction(&moved, i, u)])
            })
        };
        (0..directions.len()).map(operator).collect()
    }

    /// `D_v D_u H` for every pair `(u, v)`. A direction that several pairs share is applied to the
    /// rows once.
    pub(crate) fn hessians_along_both<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        pairs: &[(Array1<f64>, Array1<f64>)],
        rows: &[R],
    ) -> Result<Vec<RowCoeffOperator>, String> {
        let mut directions = Vec::new();
        let places: Vec<(usize, usize)> = pairs
            .iter()
            .map(|(u, v)| (place(&mut directions, u), place(&mut directions, v)))
            .collect();
        let moved = self.along_each(&directions)?;
        let operator = |(u, v): (usize, usize)| {
            self.congruence::<K, R>(2, |i| {
                let [along_u, along_v] = [u, v].map(|u| self.at_direction(&moved, i, u));
                rows[i].curvature(&[&along_u, &along_v])
            })
        };
        places.into_iter().map(operator).collect()
    }

    /// `vec(Uᵀ D_a M U)` for every coefficient `a`, one row each, where `U` is `basis` and `M` the
    /// derivative of the Hessian along the directions of `fixed`, two at most.
    ///
    /// At one row `D_a M = Xᵀ R[X e_a] X` with an `R` that is linear in its direction, so with
    /// `G = X U` it is `Σ_c X_c[a]·Gᵀ R[e_c] G`. One product of each channel's design with these
    /// numbers serves every `a`, and no matrix over the coefficients is formed (#2668). They are
    /// symmetric, and the product takes the upper half.
    pub(crate) fn along_each_within<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        fixed: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
        rows: &[R],
    ) -> Result<Array2<f64>, String> {
        self.reads(basis.nrows())?;
        let fixed = fixed.iter().map(|u| self.along(u)).collect::<Result<Vec<_>, _>>()?;
        let curvature = |i: usize, e: &[f64; K]| match fixed.as_slice() {
            [] => rows[i].curvature(&[e]),
            [u] => rows[i].curvature(&[&self.at(u, i), e]),
            [u, v] => rows[i].curvature(&[&self.at(u, i), &self.at(v, i), e]),
            _ => Err(format!("a row has no derivative along {} directions", fixed.len() + 1)),
        };
        let (reading, primaries) = (self.reading_channels(), self.moving_primaries());
        let basis = basis.to_owned();
        let width = basis.ncols();
        let half = width * (width + 1) / 2;
        let mut upper = Array2::<f64>::zeros((self.coefficient_count(), half));
        let chunk = chunk_rows(half + primaries.len() * width);
        for start in (0..rows.len()).step_by(chunk) {
            let designs = self.design_rows(&(start..(start + chunk).min(rows.len())));
            let within = self.at_primaries(&designs, &basis);
            for &c in &reading {
                let mut weighted = Array2::<f64>::zeros((designs[c].nrows(), half));
                let lines = weighted.axis_iter_mut(Axis(0)).into_par_iter().enumerate();
                lines.try_for_each_init(
                    || Array1::<f64>::zeros(width),
                    |right, (i, mut line)| {
                        let curvature = curvature(start + i, &self.unit_step(c))?;
                        for &d in &primaries {
                            right.fill(0.0);
                            let mut moved = false;
                            for &e in &primaries {
                                let entry = finite(start + i, curvature[d][e])?;
                                if entry != 0.0 {
                                    right.scaled_add(entry, &within[e].row(i));
                                    moved = true;
                                }
                            }
                            if !moved {
                                continue;
                            }
                            let mut end = 0;
                            for (s, &left) in within[d].row(i).iter().enumerate() {
                                let start = end;
                                end += width - s;
                                line.slice_mut(s![start..end]).scaled_add(left, &right.slice(s![s..]));
                            }
                        }
                        Ok::<_, String>(())
                    },
                )?;
                let mut upper_c = upper.slice_mut(s![self.ranges[c].clone(), ..]);
                upper_c += &fast_atb(&designs[c], &weighted);
            }
        }
        let mut axes = Array2::<f64>::zeros((upper.nrows(), width * width));
        for (mut axis, upper) in axes.rows_mut().into_iter().zip(upper.rows()) {
            let places = (0..width).flat_map(|s| (s..width).map(move |t| (s, t)));
            for ((s, t), &entry) in places.zip(upper) {
                axis[s * width + t] = entry;
                axis[t * width + s] = entry;
            }
        }
        Ok(axes)
    }

    /// `⟨D_a D_u H, W_b⟩` for every coefficient `a` and each symmetric `W_b` of `weights`, one
    /// matrix for every `u` of `directions`.
    ///
    /// At one row it is `Σ_c X_c[a]·⟨F[X u, e_c], X W_b Xᵀ⟩`. The products `X W_b Xᵀ` serve all
    /// directions, and no `D_a D_u H` is formed (#2668).
    pub(crate) fn along_each_against<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        directions: &[Array1<f64>],
        weights: &[Array2<f64>],
        rows: &[R],
    ) -> Result<Vec<Array2<f64>>, String> {
        for weight in weights {
            self.reads(weight.nrows())?;
            self.reads(weight.ncols())?;
        }
        let moved = self.along_each(&directions.iter().collect::<Vec<_>>())?;
        let pairs = self.primary_pairs::<K, R>(2);
        let nothing = Array2::<f64>::zeros((self.coefficient_count(), weights.len()));
        let mut traces = vec![nothing; directions.len()];
        let chunk = chunk_rows(pairs.len() * weights.len());
        for start in (0..rows.len()).step_by(chunk) {
            let designs = self.design_rows(&(start..(start + chunk).min(rows.len())));
            let held = designs[0].nrows();
            let mut grams = Array3::<f64>::zeros((weights.len(), held, pairs.len()));
            let by_weight = grams.axis_iter_mut(Axis(0)).into_par_iter().zip(weights);
            by_weight.for_each(|(mut gram, weight)| {
                let left = self.at_primaries(&designs, weight);
                for (mut column, &(a, b)) in gram.columns_mut().into_iter().zip(&pairs) {
                    for (d, right) in designs.iter().enumerate() {
                        if !self.moved[d].contains(&b) {
                            continue;
                        }
                        let left = left[a].slice(s![.., self.ranges[d].clone()]);
                        let sides = left.rows().into_iter().zip(right.rows());
                        for (slot, (left, right)) in column.iter_mut().zip(sides) {
                            *slot += left.dot(&right);
                        }
                    }
                }
            });
            for (u, traces) in traces.iter_mut().enumerate() {
                for c in self.reading_channels() {
                    let mut weighted = Array2::<f64>::zeros((held, weights.len()));
                    let lines = weighted.axis_iter_mut(Axis(0)).into_par_iter().enumerate();
                    lines.try_for_each(|(i, mut line)| {
                        let along = self.at_direction(&moved, start + i, u);
                        let fourth = rows[start + i].curvature(&[&along, &self.unit_step(c)])?;
                        // `W_b` is symmetric, so a pair of two primaries counts twice.
                        let entries = pairs.iter().map(|&(d, e)| {
                            let times = if d == e { 1.0 } else { 2.0 };
                            finite(start + i, times * fourth[d][e])
                        });
                        let entries = entries.collect::<Result<Array1<f64>, GamlssError>>()?;
                        for (slot, gram) in line.iter_mut().zip(grams.outer_iter()) {
                            *slot = gram.row(i).dot(&entries);
                        }
                        Ok::<_, String>(())
                    })?;
                    let mut traces_c = traces.slice_mut(s![self.ranges[c].clone(), ..]);
                    traces_c += &fast_atb(&designs[c], &weighted);
                }
            }
        }
        Ok(traces)
    }

    /// `term` along the unit vector of every coefficient.
    pub(crate) fn along_every_axis(
        &self,
        term: impl Fn(&Array1<f64>) -> Result<Array2<f64>, String> + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        let total = self.coefficient_count();
        (0..total)
            .into_par_iter()
            .map(|axis| {
                let mut unit = Array1::zeros(total);
                unit[axis] = 1.0;
                term(&unit)
            })
            .collect()
    }

    /// The second derivative of `tr(W H)` in the coefficients, for a fixed `W`.
    ///
    /// At one row `tr(W Jᵀ M J)` is the product of `M` with `G = J W Jᵀ`, and the second
    /// derivative of `M` along the primaries `a` and `b` is `F[e_a, e_b]`.
    pub(crate) fn trace_curvature<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        weight: &Array2<f64>,
        rows: &[R],
    ) -> Result<RowCoeffOperator, String> {
        self.reads(weight.nrows())?;
        self.reads(weight.ncols())?;
        let mut grams = vec![[[0.0; K]; K]; rows.len()];
        let chunk = chunk_rows(self.designs.len() * weight.ncols());
        for (start, grams) in (0..rows.len()).step_by(chunk).zip(grams.chunks_mut(chunk)) {
            let designs = self.design_rows(&(start..start + grams.len()));
            for (a, left) in self.at_primaries(&designs, weight).iter().enumerate() {
                for (d, right) in designs.iter().enumerate() {
                    let left = left.slice(s![.., self.ranges[d].clone()]);
                    for (gram, (left, right)) in
                        grams.iter_mut().zip(left.rows().into_iter().zip(right.rows()))
                    {
                        let part = left.dot(&right);
                        for &b in &self.moved[d] {
                            gram[a][b] += part;
                        }
                    }
                }
            }
        }
        let pairs = self.primary_pairs::<K, R>(2);
        self.congruence::<K, R>(2, |i| {
            let mut curvature = [[0.0; K]; K];
            for &(a, b) in &pairs {
                let fourth = rows[i].curvature(&[&unit(a), &unit(b)])?;
                curvature[a][b] =
                    grams[i].iter().zip(&fourth).map(|(gram, line)| dot(gram, line)).sum();
                curvature[b][a] = curvature[a][b];
            }
            Ok(curvature)
        })
    }

    /// `tr(Fᵀ (D_u H + D_b D_a H) F)` for every pair `(a, b)` of columns of `directions`, where `u`
    /// is the pair's column of `second_modes`.
    ///
    /// At one row each of these matrices is `Jᵀ M J`, so its trace is the product of `M` with
    /// `G = (J F)(J F)ᵀ`. `M` is linear in `J u`, and linear in `J a` and in `J b`: the products of
    /// `G` with `T[e_c]` and `F[e_c, e_d]` serve every pair. One walk over the rows leaves a vector
    /// over the coefficients and a matrix over the directions, where an operator for each pair
    /// walks them twice.
    pub(crate) fn second_correction_traces<const K: usize, R: RowLoss<K> + Sync>(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
        rows: &[R],
    ) -> Result<Array1<f64>, String> {
        let total = self.coefficient_count();
        for matrix in [factor, second_modes, directions] {
            self.reads(matrix.nrows())?;
        }
        // The two slots that `G` fills supply at most one derivative in `q0` each.
        let counts = |order: i32| order <= 2;
        let n = self.designs[0].matrix().nrows();
        let width = directions.ncols();
        let primaries = self.moving_primaries();
        let chunk = chunk_rows(self.designs.len() * (factor.ncols() + 2 * width));
        let mut slope = Array1::<f64>::zeros(total);
        let mut curvature = Array2::<f64>::zeros((width, width));
        for start in (0..n).step_by(chunk) {
            let chunk = start..(start + chunk).min(n);
            let designs = self.design_rows(&chunk);
            let projected = self.at_primaries(&designs, factor);
            let moved = self.at_primaries(&designs, directions);
            let contracted = chunk
                .clone()
                .into_par_iter()
                .map(|i| {
                    let (mut third, mut fourth) = ([0.0; K], [[0.0; K]; K]);
                    let mut gram = [[0.0; K]; K];
                    for (c, left) in projected.iter().enumerate() {
                        for (d, right) in projected[..=c].iter().enumerate() {
                            gram[c][d] = left.row(i - start).dot(&right.row(i - start));
                            gram[d][c] = gram[c][d];
                        }
                    }
                    let against = |matrix: [[f64; K]; K]| {
                        finite(i, gram.iter().zip(&matrix).map(|(g, m)| dot(g, m)).sum())
                    };
                    let row = &rows[i];
                    for (at, &c) in primaries.iter().enumerate() {
                        if counts(R::ORDERS[c]) {
                            third[c] = against(row.curvature(&[&unit(c)])?)?;
                        }
                        for &d in &primaries[at..] {
                            if counts(R::ORDERS[c] + R::ORDERS[d]) {
                                let value = against(row.curvature(&[&unit(c), &unit(d)])?)?;
                                fourth[c][d] = value;
                                fourth[d][c] = value;
                            }
                        }
                    }
                    Ok((third, fourth))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (c, design) in designs.iter().enumerate() {
                let third = contracted.iter().map(|(third, _)| self.through(c, third));
                let third: Array1<f64> = third.collect();
                let mut slope_c = slope.slice_mut(s![self.ranges[c].clone()]);
                slope_c += &fast_atv(design, &third);
            }
            for &c in &primaries {
                let mut weighted = Array2::<f64>::zeros((chunk.len(), width));
                for &d in &primaries {
                    let lines = weighted.rows_mut().into_iter().zip(moved[d].rows());
                    for ((mut line, moved), (_, fourth)) in lines.zip(&contracted) {
                        line.scaled_add(fourth[c][d], &moved);
                    }
                }
                curvature += &fast_atb(&moved[c], &weighted);
            }
        }
        Ok(pairs
            .iter()
            .zip(second_modes.columns())
            .map(|(&(a, b), mode)| slope.dot(&mode) + curvature[[a, b]])
            .collect())
    }
}

#[cfg(test)]
mod shared_primary_tests {
    use super::*;
    use gam_problem::HyperOperator;

    /// The row loss `w·exp(a·η)`, whose every derivative is `w·exp(a·η)` times products of `a`.
    struct Exponential {
        size: f64,
        slopes: [f64; 4],
    }

    impl RowLoss<4> for Exponential {
        const ORDERS: [i32; 4] = [0; 4];

        fn gradient(&self) -> Result<[f64; 4], String> {
            Ok(self.slopes.map(|slope| self.size * slope))
        }

        fn curvature(&self, along: &[&[f64; 4]]) -> Result<[[f64; 4]; 4], String> {
            let size: f64 = along.iter().map(|step| dot(&self.slopes, step)).product();
            Ok(self.slopes.map(|a| self.slopes.map(|b| self.size * size * a * b)))
        }
    }

    const ROWS: usize = 300;
    const TOTAL: usize = 9;

    fn wave(i: usize, j: usize, salt: usize) -> f64 {
        ((3 * i + 7 * j + 11 * salt) as f64 * 0.37).sin()
    }

    /// Two time designs that move the entry and the exit, a covariate design that moves both, and
    /// two slope designs with a primary each. With `levels` the covariate is a factor stored
    /// sparsely, else a dense array.
    fn channels(levels: bool) -> (Channels, [(usize, Array2<f64>, Moved); 5]) {
        let dense = |p: usize, salt: usize| Array2::from_shape_fn((ROWS, p), |(i, j)| wave(i, j, salt));
        let factor = Array2::from_shape_fn((ROWS, 5), |(i, j)| if i % 5 == j { 1.0 } else { 0.0 });
        let parts = [
            (0, dense(2, 1), smallvec![0]),
            (0, dense(2, 2), smallvec![1]),
            (2, if levels { factor } else { dense(5, 3) }, smallvec![0, 1]),
            (7, dense(2, 4), smallvec![2]),
            (7, dense(2, 5), smallvec![3]),
        ];
        let stored = |(start, design, moved): &(usize, Array2<f64>, Moved)| {
            let matrix = if levels && *start == 2 {
                let entries: Vec<_> = (0..ROWS)
                    .map(|i| faer::sparse::Triplet::new(i, i % 5, 1.0))
                    .collect();
                let sparse = faer::sparse::SparseColMat::try_new_from_triplets(ROWS, 5, &entries);
                DesignMatrix::from(sparse.expect("one entry to a row"))
            } else {
                DesignMatrix::from(design)
            };
            assert_eq!(matrix.has_full_rows(), !(levels && *start == 2));
            (*start, SharedDesign::new(matrix), moved.clone())
        };
        (Channels::moving(parts.iter().map(stored)), parts)
    }

    fn close(what: &str, walked: ArrayView2<'_, f64>, reference: &Array2<f64>) {
        assert_eq!(walked.dim(), reference.dim(), "{what}");
        let size = reference.iter().fold(0.0_f64, |size, entry| size.max(entry.abs()));
        let gap = (&walked - reference).iter().fold(0.0_f64, |gap, entry| gap.max(entry.abs()));
        assert!(size > 0.0, "{what} of the fixture vanishes");
        assert!(gap <= 1e-12 * size, "{what} is {gap:e} from its rows' sum, of size {size:e}");
    }

    /// Where a design moves two primaries, two designs add up at one, and two read the same
    /// coefficients, the row is still `w·exp(b·β)` in the coefficients. With its whole slope `b`
    /// written out, every walk has a closed form.
    #[test]
    fn walks_through_shared_primaries_are_those_of_the_whole_jacobian_932() {
        for levels in [false, true] {
            let (channels, parts) = channels(levels);
            let rows: Vec<Exponential> = (0..ROWS)
                .map(|i| Exponential {
                    size: 0.5 + 0.4 * wave(i, 0, 6),
                    slopes: std::array::from_fn(|a| 0.6 * wave(i, a, 7)),
                })
                .collect();
            let whole = |i: usize| {
                let mut slope = Array1::<f64>::zeros(TOTAL);
                for (start, design, moved) in &parts {
                    let through: f64 = moved.iter().map(|&a| rows[i].slopes[a]).sum();
                    slope
                        .slice_mut(s![*start..start + design.ncols()])
                        .scaled_add(through, &design.row(i));
                }
                slope
            };
            // Σ_i w_i·f(b_i)·b_i b_iᵀ, and Σ_i w_i·b_i f(b_i)ᵀ for a vector f.
            let matrix = |f: &dyn Fn(&Array1<f64>) -> f64| {
                (0..ROWS).fold(Array2::<f64>::zeros((TOTAL, TOTAL)), |sum, i| {
                    let b = whole(i);
                    let column = b.view().insert_axis(Axis(1));
                    sum + column.dot(&column.t()) * (rows[i].size * f(&b))
                })
            };
            let table = |f: &dyn Fn(&Array1<f64>) -> Array1<f64>| {
                (0..ROWS).map(|i| (rows[i].size, whole(i))).fold(None, |sum, (size, b)| {
                    let entries = f(&b);
                    let part = b.insert_axis(Axis(1)).dot(&entries.insert_axis(Axis(0))) * size;
                    Some(sum.map_or_else(|| part.clone(), |sum: Array2<f64>| sum + &part))
                })
                .expect("the fixture has rows")
            };
            let direction = |salt: usize| Array1::from_shape_fn(TOTAL, |j| wave(j, 2, salt));
            let (u, v) = (direction(8), direction(9));
            let factor = Array2::from_shape_fn((TOTAL, 3), |(j, k)| wave(j, k, 10));
            let weight = factor.dot(&factor.t());

            let gradient = channels.gradient(&rows).expect("s").insert_axis(Axis(1));
            close("s", gradient.view(), &table(&|_| Array1::ones(1)));
            let hessian = channels.hessian(&rows).expect("H").to_dense();
            close("H", hessian.view(), &matrix(&|_| 1.0));
            assert_eq!(hessian, hessian.t(), "H is not exactly symmetric");
            let along = channels.hessians_along(&[u.clone()], &rows).expect("D_u H");
            close("D_u H", along[0].to_dense().view(), &matrix(&|b| b.dot(&u)));
            let pair = [(u.clone(), v.clone())];
            let both = channels.hessians_along_both(&pair, &rows).expect("D_v D_u H");
            close("D_v D_u H", both[0].to_dense().view(), &matrix(&|b| b.dot(&u) * b.dot(&v)));
            let curvature = channels.trace_curvature(&weight, &rows).expect("trace curvature");
            let energy = |b: &Array1<f64>| b.dot(&weight.dot(b));
            close("the trace's curvature", curvature.to_dense().view(), &matrix(&energy));

            let squares = |b: &Array1<f64>| {
                let image = factor.t().dot(b);
                Array1::from_shape_fn(9, |at| image[at / 3] * image[at % 3])
            };
            for fixed in [vec![], vec![&u], vec![&u, &v]] {
                let within = channels.along_each_within(&fixed, factor.view(), &rows).expect("axes");
                let step = |b: &Array1<f64>| fixed.iter().map(|w| b.dot(*w)).product::<f64>();
                close("Uᵀ D_a M U", within.view(), &table(&|b| squares(b) * step(b)));
            }
            let weights = [weight.clone()];
            let against = channels.along_each_against(&[u.clone()], &weights, &rows).expect("axes");
            let slope = |b: &Array1<f64>| Array1::from_elem(1, b.dot(&u) * energy(b));
            close("⟨D_a D_u H, W⟩", against[0].view(), &table(&slope));

            let directions = ndarray::stack(Axis(1), &[u.view(), v.view()]).expect("two columns");
            let mode = direction(11);
            let modes = mode.clone().insert_axis(Axis(1));
            let traces = channels.second_correction_traces(&factor, &modes, &directions, &[(0, 1)], &rows);
            let reference = (0..ROWS).map(|i| {
                let b = whole(i);
                rows[i].size * energy(&b) * (b.dot(&mode) + b.dot(&u) * b.dot(&v))
            });
            let traces = traces.expect("second corrections").insert_axis(Axis(1));
            let reference = Array2::from_elem((1, 1), reference.sum::<f64>());
            close("the second correction", traces.view(), &reference);
        }
    }
}
