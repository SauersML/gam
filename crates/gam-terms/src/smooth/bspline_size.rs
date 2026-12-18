//! The size a one-dimensional B-spline smooth needs, read from the working
//! model of a converged fit.
//!
//! Around a converged fit a smooth `f` sees Gaussian data: its partial working
//! response `z = f̂ + (y* − η̂)` with the working weights `W`. The penalty
//! `λ∫(f″)²` is a functional of the curve, so every size of the term's nested
//! chain poses the same prior to those data, and a size's restricted
//! likelihood says how much of the signal its span can carry. The rows are
//! banded and are read once, for the largest size: its triangle holds those of all
//! the smaller ones. A size then costs `O(k)` per `λ`, and every size is
//! scored, not only the next one: a tone no small span resolves shows no gain at
//! all until the span that resolves it. A function no row sees costs a size
//! nothing: it adds `ρ` to `ln|G + λS|`, which the rank of `S` takes away again.
//!
//! The curves of an `fs` smooth, one for each group, share their knots and `λ` and no
//! row, so their evidences add up. The spreads of the groups' levels and slopes are left
//! out: they say nothing of the bends that a size adds.

use super::size_score::{Evidence, LANES, Lanes, Noise, Scale, SizeScore};
use super::{AdaptiveResolution, FactorSmoothFlavour, SmoothBasisSpec};
use crate::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineEndpointBoundaryCondition,
    BSplineKnotPlacement, BSplineKnotSpec, BandedRows, BasisError, BsplineRows,
    OneDimensionalBoundary, automatic_knot_vector, refined_internal_knots,
};
use gam_math::roundoff::accumulation_growth;
use gam_math::special::gauss_legendre;
use gam_problem::log_gradient_resolution;
use ndarray::{Array1, ArrayView1, ArrayView2, Zip, s};
use rayon::prelude::*;

/// The working data of one smooth.
pub struct WorkingData<'a> {
    pub response: ArrayView1<'a, f64>,
    pub weights: ArrayView1<'a, f64>,
    pub scale: Scale,
    /// How often each row was seen. Once without.
    pub copies: Option<ArrayView1<'a, f64>>,
}

impl WorkingData<'_> {
    /// The number of rows that carry weight, each as often as it was seen.
    pub(super) fn rows(&self) -> f64 {
        let seen = self.weights.iter().enumerate().filter(|(_, weight)| **weight > 0.0);
        seen.map(|(row, _)| self.copies.map_or(1.0, |copies| copies[row])).sum()
    }

    /// Whether the weighted sum of squares `misfit` is at most a millionth of the
    /// response's own: the curve is then missed by a thousandth of its spread.
    ///
    /// The evidence sets no such limit. Without noise every larger basis is
    /// better, down to rounding, and nobody sees the difference.
    pub fn is_met_by(&self, misfit: f64) -> bool {
        let mean = self.weights.dot(&self.response) / self.weights.sum();
        let rows = self.weights.iter().zip(&self.response);
        misfit <= 1e-6 * rows.map(|(weight, y)| weight * (y - mean).powi(2)).sum::<f64>()
    }
}

/// A size of a smooth's nested chain, at the strength its evidence is best at.
#[derive(Clone, Debug)]
pub struct ScoredSize {
    pub resolution: AdaptiveResolution,
    /// `ln λ` of its penalty before the normalization, for a B-spline `λ∫(f″)²`. Not finite
    /// where no size has an evidence.
    pub log_strength: f64,
    /// The log evidence it gives up against the size the smooth needs.
    pub loss: f64,
}

/// The sizes of a smooth up to the one it needs.
#[derive(Clone, Debug)]
pub struct NeededSizes {
    /// From the size the basis has to the one it needs, without those that give up no
    /// less than a smaller one: the losses fall, and the last one is zero.
    pub sizes: Vec<ScoredSize>,
    /// The degrees of freedom of the curve at the size the basis has.
    pub edf: f64,
    /// Whether the data or the evidence of the sizes decide it. They do not where
    /// rounding moves that evidence by a whole degree of freedom.
    pub certified: bool,
}

/// Whether [`needed_internal_knots`] can score the sizes of an open B-spline with this `spec`
/// from `internal_knots` on.
fn scores_sizes_of(spec: &BSplineBasisSpec, internal_knots: usize) -> bool {
    let lost = Ends::new(spec.boundary_conditions).lost;
    spec.penalty_order == 2
        && spec.degree >= 2
        && matches!(spec.boundary, OneDimensionalBoundary::Open)
        && !spec.boundary_conditions.has_nonzero_anchor()
        && internal_knots >= lost[0] + lost[1]
}

/// The sizes of `basis` for `data`, from the one it has to the one it needs: the
/// smallest size of its nested chain, up to `limit`, that meets the data
/// ([`WorkingData::is_met_by`]) or whose evidence no other size betters by more
/// than its criterion resolves.
///
/// Knots in the fullest intervals reach a thin tail last. A curve that bends there as much as
/// among most of the rows needs very many of them and few even ones, and one that bends where
/// the rows are needs it the other way round. The prior is the same on both, so their evidences
/// compare: where the chain of the fullest intervals asks for more than its next size, fewer
/// even knots are scored as well. A given number of knots that nobody placed has one size, and as
/// many even ones are its only other choice, if `limit` leaves room for them.
///
/// `None` for a basis this score does not cover: it needs one automatically
/// sized open B-spline of one column under `∫(f″)²`, that times a `by=` variable, or
/// one such curve for each group (`fs`), with no end fixed at a value other than zero,
/// at least one internal knot for every coefficient its ends take away, and no fewer
/// than the root of its chain, from which on the sizes are nested. It knows nothing of a shape
/// constraint; the refit at the size decides.
pub fn needed_internal_knots(
    basis: &SmoothBasisSpec,
    values: ArrayView2<'_, f64>,
    limit: usize,
    data: &WorkingData<'_>,
) -> Result<Option<NeededSizes>, BasisError> {
    if let SmoothBasisSpec::ByVariable { inner, by_col, by } = basis {
        // `w(z − bf)² = wb²(z/b − f)²`. The rows with `b = 0` keep their place in
        // the covariate, where they help to lay the knots.
        let factor = values.column(*by_col).mapv(|value| by.factor(value));
        let weights = &factor * &factor * data.weights;
        let response = Zip::from(data.response)
            .and(&factor)
            .map_collect(|&z, &b| if b == 0.0 { 0.0 } else { z / b });
        let data = WorkingData { response: response.view(), weights: weights.view(), ..*data };
        return needed_internal_knots(inner, values, limit, &data);
    }
    let (feature_col, spec, group_col) = match basis {
        SmoothBasisSpec::BSpline1D { feature_col, spec } => (*feature_col, spec, None),
        SmoothBasisSpec::FactorSmooth { spec }
            if matches!(spec.flavour, FactorSmoothFlavour::Fs) =>
        {
            (spec.feature_col, &spec.marginal, Some(spec.group_col))
        }
        _ => return Ok(None),
    };
    let x = values.column(feature_col);
    let (num_internal_knots, placement, range) = match &spec.knotspec {
        BSplineKnotSpec::Automatic { num_internal_knots, placement, .. } => {
            (*num_internal_knots, *placement, None)
        }
        BSplineKnotSpec::Generate { num_internal_knots, data_range: (low, high) } => {
            (*num_internal_knots, BSplineKnotPlacement::Uniform, Some(vec![*low, *high]))
        }
        _ => return Ok(None),
    };
    if !scores_sizes_of(spec, num_internal_knots) {
        return Ok(None);
    }
    let ends = Ends::new(spec.boundary_conditions);
    let group = |row: usize| {
        group_col.map_or(0, |column| gam_data::canonical_level_bits(values[[row, column]]))
    };
    // What a row is sorted by stands beside it, so the sort doesn't look it up in the table.
    let mut order: Vec<(u64, f64, usize)> =
        x.iter().enumerate().map(|(row, &x)| (group(row), x, row)).collect();
    order.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
    });
    let curves: Vec<usize> = order.chunk_by(|a, b| a.0 == b.0).map(<[_]>::len).collect();
    let sorted = |column: ArrayView1<'_, f64>| -> Array1<f64> {
        order.iter().map(|&(.., row)| column[row]).collect()
    };
    let (x, response, weights) = (sorted(x), sorted(data.response), sorted(data.weights));
    // Every size lays its knots over the same values. In order, no size has to sort them again.
    let mut laid_over = range.unwrap_or_else(|| x.to_vec());
    laid_over.sort_by(f64::total_cmp);
    let laid_over = Array1::from(laid_over);
    let copies = data.copies.map(sorted);
    let data = WorkingData {
        response: response.view(),
        weights: weights.view(),
        scale: data.scale,
        copies: copies.as_ref().map(|copies| copies.view()),
    };
    let next = |&size: &usize| Some(refined_internal_knots(size)).filter(|&next| next <= limit);
    let sizes: Vec<usize> = std::iter::successors(Some(num_internal_knots), next).collect();
    let resolution_at = |size: usize, placement: BSplineKnotPlacement| match placement {
        // The knots of an `fs` smooth are always even.
        BSplineKnotPlacement::Uniform if group_col.is_none() => AdaptiveResolution::EvenKnots(size),
        _ => AdaptiveResolution::InternalKnots(size),
    };
    let score = |sizes: &[usize],
                 placement: BSplineKnotPlacement|
     -> Result<Vec<Option<Scored>>, BasisError> {
        let laid = sizes
            .par_iter()
            .map(|&size| {
                let knots = automatic_knot_vector(laid_over.view(), size, placement, spec.degree)?;
                BsplineRows::new(knots.view(), spec.degree, 0)?;
                Ok(knots)
            })
            .collect::<Vec<Result<Array1<f64>, BasisError>>>();
        let mut chain = Vec::with_capacity(sizes.len());
        for knots in laid {
            match knots {
                Ok(knots) => chain.push(knots),
                Err(error) if chain.is_empty() => return Err(error),
                // The chain ends with the largest size these rows can carry.
                Err(_) => break,
            }
        }
        let finest = &chain[chain.len() - 1];
        let mut rows = vec![Rows::of_curves(x.view(), &data, &curves, finest, spec.degree)?];
        for (at, pair) in chain.windows(2).rev().enumerate() {
            let coarser = |curve: &Rows| curve.coarsened(&pair[1], &pair[0]);
            let coarser: Vec<Rows> = rows[at].iter().map(coarser).collect();
            rows.push(coarser);
        }
        rows.reverse();
        rows.par_iter()
            .zip(&chain)
            .zip(sizes)
            .map(|((rows, knots), &size)| {
                let model = SizeModel::new(rows, knots, spec.degree, &ends)?;
                Ok(model.best_evidence().map(|best| Scored {
                    resolution: resolution_at(size, placement),
                    bar: best.value + model.resolution(),
                    met: data.is_met_by(best.misfit),
                    best,
                }))
            })
            .collect()
    };
    if placement == BSplineKnotPlacement::QuantileOrUniform {
        let given = &sizes[..1];
        let first = score(given, placement)?.pop().flatten();
        let even = if limit >= num_internal_knots && first.is_some() {
            score(given, BSplineKnotPlacement::Uniform)?.pop().flatten()
        } else {
            None
        };
        let unscored = resolution_at(num_internal_knots, placement);
        return Ok(Some(better_place(first, even, unscored)));
    }
    let chain = score(&sizes, placement)?;
    // Without a finite evidence the larger sizes are not known to be no better.
    let all_compared = chain.iter().all(Option::is_some);
    let mut scored: Vec<Scored> = chain.into_iter().map_while(|size| size).collect();
    let smallest_enough = |scored: &[Scored]| {
        let bar = scored.iter().map(|size| size.bar).fold(f64::INFINITY, f64::min);
        scored.iter().position(|size| size.met || size.best.value <= bar)
    };
    if placement == BSplineKnotPlacement::Fullest
        && let Some(needed) = smallest_enough(&scored)
        && needed > 1
    {
        let even = score(&sizes[1..needed], BSplineKnotPlacement::Uniform)?;
        scored.extend(even.into_iter().map_while(|size| size));
        // Of two with as many knots the better one comes first.
        scored.sort_by(|a, b| {
            let sizes = a.resolution.scalar().cmp(&b.resolution.scalar());
            sizes.then_with(|| a.best.value.total_cmp(&b.best.value))
        });
    }
    let Some(needed) = smallest_enough(&scored) else {
        let resolution = resolution_at(sizes[0], placement);
        let size = ScoredSize { resolution, log_strength: f64::NAN, loss: 0.0 };
        return Ok(Some(NeededSizes { sizes: vec![size], edf: 0.0, certified: false }));
    };
    let mut choices: Vec<ScoredSize> = Vec::new();
    for Scored { resolution, best, .. } in &scored[..=needed] {
        let loss = (best.value - scored[needed].best.value).max(0.0);
        if choices.last().is_none_or(|smaller| loss < smaller.loss) {
            let resolution = resolution.clone();
            choices.push(ScoredSize { resolution, log_strength: best.rho, loss });
        }
    }
    let chosen = &scored[needed];
    Ok(Some(NeededSizes {
        sizes: choices,
        edf: scored[0].best.free,
        certified: chosen.met || (all_compared && chosen.best.rounding < 1.0),
    }))
}

/// A size at its best strength.
struct Scored {
    resolution: AdaptiveResolution,
    best: Evidence,
    /// The highest value at which a smaller size still does as well as this one.
    bar: f64,
    /// Whether it meets the data.
    met: bool,
}

/// The choice between two places for as many knots: the `first`, and `even` ones after it if their
/// evidence is better by more than its criterion resolves. Without the evidence of one of them, or
/// where rounding moves it by a whole degree of freedom, there is no reason to change. `unscored` is
/// the size the basis has.
fn better_place(
    first: Option<Scored>,
    even: Option<Scored>,
    unscored: AdaptiveResolution,
) -> NeededSizes {
    let Some(first) = first else {
        let only = ScoredSize { resolution: unscored, log_strength: f64::NAN, loss: 0.0 };
        return NeededSizes { sizes: vec![only], edf: 1.0, certified: true };
    };
    let even = even.filter(|even| {
        let known = first.best.rounding < 1.0 && even.best.rounding < 1.0;
        known && !first.met && first.best.value > even.bar
    });
    let edf = first.best.free;
    let loss = even.as_ref().map_or(0.0, |even| first.best.value - even.best.value);
    let choices = std::iter::once((first, loss)).chain(even.map(|even| (even, 0.0)));
    let sizes = choices.map(|(Scored { resolution, best, .. }, loss)| ScoredSize {
        resolution,
        log_strength: best.rho,
        loss,
    });
    NeededSizes { sizes: sizes.collect(), edf, certified: true }
}

/// What the conditions at the ends leave of the coefficients. On knots repeated
/// at an end the outermost coefficient is the curve's value there, and it equals
/// the next one where the curve is flat. So a flat end makes one coefficient of
/// these two, and an end that is flat at zero removes both.
struct Ends {
    /// The coefficients lost on the left and on the right.
    lost: [usize; 2],
    /// The dimension of the straight lines that meet the conditions.
    lines: usize,
}

impl Ends {
    fn new(conditions: BSplineBoundaryConditions) -> Self {
        let lost = [conditions.left, conditions.right].map(|end| match end {
            BSplineEndpointBoundaryCondition::Free => 0,
            BSplineEndpointBoundaryCondition::Clamped => 1,
            BSplineEndpointBoundaryCondition::Anchored { .. } => 2,
        });
        let lines = if lost == [0, 0] { 2 } else { usize::from(!lost.contains(&2)) };
        Self { lost, lines }
    }

    /// Rewrite the stretch `row` from column `first` of `size` free coefficients
    /// for those that are left, and return its first column there.
    fn restrict(&self, first: usize, size: usize, row: &mut [f64]) -> usize {
        let [left, right] = self.lost;
        let width = row.len();
        if left == 1 && first == 0 {
            row[1] += row[0];
        }
        if right == 1 && first + width == size {
            row[width - 2] += row[width - 1];
        }
        let beyond = (first + width + right).saturating_sub(size);
        row[width - beyond..].fill(0.0);
        let start = first.saturating_sub(left).min(size - left - right - width);
        if start + left > first {
            let shift = start + left - first;
            row.copy_within(shift.., 0);
            row[width - shift..].fill(0.0);
        } else {
            let shift = first - start - left;
            row.copy_within(..width - shift, shift);
            row[..shift].fill(0.0);
        }
        start
    }
}

/// Weighted rows rotated one at a time into `D^½R`, where `R` is upper triangular with
/// a unit diagonal, so that `RᵀDR` is the sum of their squares. That sum itself is never
/// formed: `G + λS` loses `G` to rounding long before `λ` turns the curve into its
/// straight line. Kept apart from `R`, `D` needs no square roots (Gentleman 1973).
struct Triangle {
    /// The entries a row has from its diagonal on.
    width: usize,
    /// The rows of `R`, each with its entry of `D` in the place of the one.
    band: Vec<f64>,
    /// The rotated responses.
    rhs: Vec<f64>,
    /// The squared part of the responses that no coefficient reaches.
    misfit: f64,
}

impl Triangle {
    fn zeros(size: usize, width: usize) -> Self {
        Self { width, band: vec![0.0; size * width], rhs: vec![0.0; size], misfit: 0.0 }
    }

    fn row(&self, row: usize) -> &[f64] {
        &self.band[row * self.width..][..self.width]
    }

    /// Add a row of this `weight` whose nonzero stretch `entries` starts at column
    /// `first`. Rows come in the order of `first`, so the triangle holds nothing right of
    /// this stretch and `width` rotations use the row up.
    fn push(&mut self, first: usize, entries: &mut [f64], mut response: f64, mut weight: f64) {
        let width = self.width;
        let rows = self.band[first * width..].chunks_exact_mut(width);
        for (at, (kept, rhs)) in rows.zip(&mut self.rhs[first..]).take(width).enumerate() {
            let lead = entries[at];
            let total = kept[0] + weight * lead * lead;
            // Below this the product loses digits, and the entry is nothing beside the
            // rounding of any other.
            if weight * lead * lead < f64::MIN_POSITIVE {
                continue;
            }
            let (keep, take) = (kept[0] / total, weight * lead / total);
            let rotate = |kept: &mut f64, entry: &mut f64| {
                (*kept, *entry) = (keep * *kept + take * *entry, *entry - lead * *kept);
            };
            kept[1..].iter_mut().zip(&mut entries[at + 1..]).for_each(|(k, e)| rotate(k, e));
            rotate(rhs, &mut response);
            kept[0] = total;
            weight *= keep;
        }
        self.misfit += weight * response * response;
    }

    /// `ln` of the determinant of the leading `size` rows and columns of `RᵀDR`.
    fn log_det(&self, size: usize) -> f64 {
        self.band.chunks_exact(self.width).take(size).map(|row| row[0].ln()).sum()
    }

    /// The triangle for `size` columns of the same rows, each rewritten by `place`, which
    /// gets the first column of a stretch and returns its new one.
    fn carried(&self, size: usize, mut place: impl FnMut(usize, &mut [f64]) -> usize) -> Self {
        let mut carried = Self { misfit: self.misfit, ..Self::zeros(size, self.width) };
        let mut stretch = vec![0.0; self.width];
        for (column, &response) in self.rhs.iter().enumerate() {
            let row = self.row(column);
            // The last rows are shorter, and start with zeros here.
            let first = column.min(self.rhs.len() - self.width);
            let lead = column - first;
            stretch[..lead].fill(0.0);
            stretch[lead] = 1.0;
            stretch[lead + 1..].copy_from_slice(&row[1..self.width - lead]);
            let onto = place(first, &mut stretch);
            carried.push(onto, &mut stretch, response, row[0]);
        }
        carried
    }

    /// The diagonal of `RᵀDR`.
    fn diagonal(&self) -> Vec<f64> {
        let mut diagonal = vec![0.0; self.rhs.len()];
        for (row, entries) in self.band.chunks_exact(self.width).enumerate() {
            diagonal[row] += entries[0];
            let sums = diagonal[row + 1..].iter_mut().zip(&entries[1..]);
            sums.for_each(|(sum, entry)| *sum += entries[0] * entry * entry);
        }
        diagonal
    }
}

/// The rows of one curve on the free coefficients of a basis, and what they say
/// whatever the basis is.
struct Rows {
    /// The weighted rows `B` with their responses, a root of `BᵀWB`.
    seen: Triangle,
    weight: f64,
    /// The weighted squares of the covariate about its mean.
    spread: f64,
    /// Those of the response.
    response_spread: f64,
    /// [`WorkingData::rows`].
    count: f64,
    scale: Scale,
}

impl Rows {
    /// `curves` counts the rows of each curve. They follow each other, and `x` ascends
    /// within each.
    fn of_curves(
        x: ArrayView1<'_, f64>,
        data: &WorkingData<'_>,
        curves: &[usize],
        knots: &Array1<f64>,
        degree: usize,
    ) -> Result<Vec<Self>, BasisError> {
        let mut end = 0;
        let read = |rows: &usize| {
            let own = s![end..end + rows];
            end += rows;
            let (response, weights) = (data.response.slice(own), data.weights.slice(own));
            let copies = data.copies.as_ref().map(|copies| copies.slice(own));
            let data = WorkingData { response, weights, scale: data.scale, copies };
            Self::read(x.slice(own), &data, knots, degree)
        };
        curves.iter().map(read).collect()
    }

    /// `x` ascends.
    fn read(
        x: ArrayView1<'_, f64>,
        data: &WorkingData<'_>,
        knots: &Array1<f64>,
        degree: usize,
    ) -> Result<Self, BasisError> {
        let basis = BsplineRows::new(knots.view(), degree, 0)?;
        let mut seen = Triangle::zeros(basis.ncols(), basis.support());
        let mut row = vec![0.0; basis.support()];
        for ((&x, &weight), &response) in x.iter().zip(data.weights).zip(data.response) {
            let first = basis.row(x, &mut row);
            seen.push(first, &mut row, response, weight);
        }
        let weight = data.weights.sum();
        let spread = |values: ArrayView1<'_, f64>| {
            let mean = data.weights.dot(&values) / weight;
            let rows = values.iter().zip(data.weights);
            rows.map(|(value, weight)| weight * (value - mean).powi(2)).sum::<f64>()
        };
        Ok(Self {
            seen,
            weight,
            spread: spread(x),
            response_spread: spread(data.response),
            count: data.rows(),
            scale: data.scale,
        })
    }

    /// The same rows on the basis with the knots `coarse`, all of them among the knots `fine`
    /// of this one. Each curve of that basis is one of this, and its coefficient `i` here is
    /// its polar form at the knots `i + 1..=i + degree` (Oslo algorithm: Cohen, Lyche and
    /// Riesenfeld 1980). The functions of a fine span lie on one coarse span, so a row keeps
    /// its width.
    fn coarsened(&self, fine: &Array1<f64>, coarse: &Array1<f64>) -> Self {
        let width = self.seen.width;
        let (degree, size) = (width - 1, self.seen.rhs.len());
        let mut shares = vec![0.0; size * width];
        let mut starts = Vec::with_capacity(size);
        let mut span = degree;
        for (column, shares) in shares.chunks_exact_mut(width).enumerate() {
            while coarse[span + 1] <= fine[column] {
                span += 1;
            }
            starts.push(span - degree);
            shares[0] = 1.0;
            for level in 1..=degree {
                let at = fine[column + level];
                let mut carry = 0.0;
                for (entry, share) in shares[..level].iter_mut().enumerate() {
                    let right = coarse[span + 1 + entry];
                    let left = coarse[span + 1 + entry - level];
                    let part = *share / (right - left);
                    *share = carry + (right - at) * part;
                    carry = (at - left) * part;
                }
                shares[level] = carry;
            }
        }
        let mut sums = vec![0.0; width];
        let place = |first: usize, row: &mut [f64]| {
            let onto = starts[first + degree];
            sums.fill(0.0);
            for (column, &entry) in (first..).zip(&*row) {
                // The functions before `onto` end where this span begins, and have no share.
                let shares = &shares[column * width..][onto - starts[column]..width];
                sums.iter_mut().zip(shares).for_each(|(sum, share)| *sum += entry * share);
            }
            row.copy_from_slice(&sums);
            onto
        };
        Self { seen: self.seen.carried(coarse.len() - width, place), ..*self }
    }
}

/// The rows of the data and of the penalty at [`LANES`] strengths, rotated into one
/// triangle for each of them. Only the `width` rows that later ones still reach are kept.
struct Sweep {
    width: usize,
    /// The rows as in [`Triangle`], lane beside lane, each with its rotated response at the
    /// end. Row `c` is in the place `c mod width`.
    band: Vec<Lanes>,
    /// Their derivatives by `ρ`.
    slopes: Vec<Lanes>,
    /// The row to rotate with its response, and its derivative.
    entries: Vec<Lanes>,
    changes: Vec<Lanes>,
    found: Swept,
}

/// What [`Sweep::run`] finds at each strength.
struct Swept {
    log_det: Lanes,
    /// `tr((RᵀDR)⁻¹λS)`.
    penalized: Lanes,
    misfit: Lanes,
    /// The derivative of `misfit` by `ρ`.
    bent: Lanes,
}

impl Swept {
    fn add(&mut self, other: &Self) {
        for lane in 0..LANES {
            self.log_det[lane] += other.log_det[lane];
            self.penalized[lane] += other.penalized[lane];
            self.misfit[lane] += other.misfit[lane];
            self.bent[lane] += other.bent[lane];
        }
    }
}

impl Sweep {
    /// The sweep, compiled for `fma,avx2` too, which the CPU gets where it has them.
    fn run(seen: &Triangle, bending: &Triangle, bent: usize, strengths: Lanes) -> Swept {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "fma,avx2")]
            fn wide(seen: &Triangle, bending: &Triangle, bent: usize, strengths: Lanes) -> Swept {
                Sweep::run_body(seen, bending, bent, strengths)
            }
            if std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                // SAFETY: the two probes are for exactly the features `wide` enables.
                return unsafe { wide(seen, bending, bent, strengths) };
            }
        }
        Self::run_body(seen, bending, bent, strengths)
    }

    /// Row `c` of the triangle is final once the rows that start at `c` are in. Its entry
    /// of `D` is the least of `vᵀ(G + λS)v` over the `v` that end in a one at `c`, so its
    /// derivative by `ρ` is `λvᵀSv` at that `v`, between nothing and all of it. The
    /// shares sum to `tr((G + λS)⁻¹λS)`, the derivative of `ln|G + λS|`.
    #[inline(always)]
    fn run_body(seen: &Triangle, bending: &Triangle, bent: usize, strengths: Lanes) -> Swept {
        let (size, width) = (seen.rhs.len(), seen.width);
        let none = [0.0; LANES];
        let mut sweep = Self {
            width,
            band: vec![none; width * (width + 1)],
            slopes: vec![none; width * (width + 1)],
            entries: vec![none; width + 1],
            changes: vec![none; width + 1],
            found: Swept {
                log_det: none,
                penalized: none,
                misfit: [seen.misfit; LANES],
                bent: none,
            },
        };
        let mut log_det = LogProduct::ONE;
        for column in 0..size {
            let data = seen.row(column);
            sweep.rotate(column, data, seen.rhs[column], [data[0]; LANES], none);
            if column < bent {
                let bend = bending.row(column);
                let weight = strengths.map(|strength| strength * bend[0]);
                sweep.rotate(column, bend, 0.0, weight, weight);
            }
            let place = column % width * (width + 1);
            let (whole, slope) = (sweep.band[place], sweep.slopes[place]);
            log_det.times(&whole);
            for lane in 0..LANES {
                sweep.found.penalized[lane] += (slope[lane] / whole[lane]).clamp(0.0, 1.0);
            }
            // The place of a row that nothing reaches any more is that of the next one.
            sweep.band[place..][..=width].fill(none);
            sweep.slopes[place..][..=width].fill(none);
        }
        let bent = sweep.found.bent.map(|bent| bent.max(0.0));
        Swept { log_det: log_det.ln(), bent, ..sweep.found }
    }

    /// Add a row that starts at column `first` with a one in the place of its `row[0]`. Its
    /// `weight` and that weight's derivative `growth` differ between the lanes.
    #[inline(always)]
    fn rotate(&mut self, first: usize, row: &[f64], response: f64, weight: Lanes, growth: Lanes) {
        let width = self.width;
        let (mut weight, mut growth) = (weight, growth);
        self.entries.iter_mut().zip(row).for_each(|(lanes, &entry)| *lanes = [entry; LANES]);
        self.entries[0] = [1.0; LANES];
        self.entries[width] = [response; LANES];
        self.changes.fill([0.0; LANES]);
        for at in 0..width {
            let place = (first + at) % width * (width + 1);
            let kept = &mut self.band[place..][..=width];
            let slopes = &mut self.slopes[place..][..=width];
            let (lead, turn) = (self.entries[at], self.changes[at]);
            let (mut keep, mut take) = ([0.0; LANES], [0.0; LANES]);
            let (mut keeps, mut takes) = ([0.0; LANES], [0.0; LANES]);
            for lane in 0..LANES {
                let heavy = weight[lane] * lead[lane];
                let total = kept[0][lane] + heavy * lead[lane];
                let rise = growth[lane] * lead[lane] + weight[lane] * turn[lane];
                let slope = slopes[0][lane] + (rise + weight[lane] * turn[lane]) * lead[lane];
                // Nothing has reached an empty column yet, and this row doesn't either.
                let empty = total < f64::MIN_POSITIVE;
                let share = if empty { 0.0 } else { total.recip() };
                keep[lane] = if empty { 1.0 } else { kept[0][lane] * share };
                take[lane] = heavy * share;
                keeps[lane] = (slopes[0][lane] - keep[lane] * slope) * share;
                takes[lane] = (rise - take[lane] * slope) * share;
                kept[0][lane] = total;
                slopes[0][lane] = slope;
                growth[lane] = growth[lane] * keep[lane] + weight[lane] * keeps[lane];
                weight[lane] *= keep[lane];
            }
            // The entries right of the diagonal, and the response.
            let beside = (1..width - at).map(|right| (right, at + right));
            for (right, along) in beside.chain([(width, width)]) {
                let (kept, slopes) = (&mut kept[right], &mut slopes[right]);
                let (entry, change) = (&mut self.entries[along], &mut self.changes[along]);
                for lane in 0..LANES {
                    let (k, s, e, c) = (kept[lane], slopes[lane], entry[lane], change[lane]);
                    entry[lane] = e - lead[lane] * k;
                    change[lane] = c - turn[lane] * k - lead[lane] * s;
                    kept[lane] = keep[lane] * k + take[lane] * e;
                    slopes[lane] =
                        keeps[lane] * k + keep[lane] * s + takes[lane] * e + take[lane] * c;
                }
            }
        }
        let (left, change) = (self.entries[width], self.changes[width]);
        for lane in 0..LANES {
            self.found.misfit[lane] += weight[lane] * left[lane] * left[lane];
            self.found.bent[lane] +=
                (growth[lane] * left[lane] + 2.0 * weight[lane] * change[lane]) * left[lane];
        }
    }
}

/// `ln` of a product of positive numbers, taken once: the exponents of the factors are
/// summed apart, and their mantissas multiplied.
struct LogProduct {
    mantissa: Lanes,
    exponent: Lanes,
    least: Lanes,
    factors: usize,
}

impl LogProduct {
    const ONE: Self = Self {
        mantissa: [1.0; LANES],
        exponent: [0.0; LANES],
        least: [f64::INFINITY; LANES],
        factors: 0,
    };
    /// The place of the exponent in the bits of a number.
    const PLACE: u32 = f64::MANTISSA_DIGITS - 1;

    #[inline(always)]
    fn times(&mut self, factor: &Lanes) {
        self.factors += 1;
        for lane in 0..LANES {
            let bits = factor[lane].to_bits();
            let mantissa = (bits & ((1 << Self::PLACE) - 1)) | 1.0_f64.to_bits();
            self.mantissa[lane] *= f64::from_bits(mantissa);
            self.exponent[lane] += (bits >> Self::PLACE) as i32 as f64;
            self.least[lane] = self.least[lane].min(factor[lane]);
        }
        // Each mantissa is below two, so these are below the largest number.
        if self.factors % 1000 == 0 {
            for lane in 0..LANES {
                let exponent = self.mantissa[lane].log2().floor();
                self.mantissa[lane] *= (-exponent).exp2();
                self.exponent[lane] += exponent;
            }
        }
    }

    /// `−∞` where a factor is zero.
    fn ln(&self) -> Lanes {
        let one = (self.factors * (1.0_f64.to_bits() >> Self::PLACE) as usize) as f64;
        std::array::from_fn(|lane| {
            if self.least[lane] < f64::MIN_POSITIVE {
                return f64::NEG_INFINITY;
            }
            self.mantissa[lane].ln() + (self.exponent[lane] - one) * std::f64::consts::LN_2
        })
    }
}

/// One size of a chain against the working data.
struct SizeModel {
    /// The rows of each curve on the coefficients that the ends leave, a root of `G`.
    seen: Vec<Triangle>,
    /// A root of the penalty of one curve. Its last two rows are zero but for rounding,
    /// the straight lines being free, and are left out.
    bending: Triangle,
    /// The curves whose rows are all at one place. Each is free to meet their mean there,
    /// so they say nothing of a bend, only of the noise.
    at_one_place: f64,
    /// The weighted squares by which those rows miss their means.
    apart: f64,
    /// [`WorkingData::rows`].
    observations: f64,
    noise: Noise,
    /// The dimension of the straight lines, which no penalty holds, of one curve.
    lines: usize,
    /// The range of `ρ` outside which the penalty is nothing or everything. It does
    /// not go below `hidden`.
    domain: (f64, f64),
    /// The `ρ` at which the rounding of the data's rows is as large as the penalty.
    hidden: f64,
    /// What that rounding is beside the least that the rows say about a straight line,
    /// over all curves.
    loose: f64,
    /// `ln|ZᵀZ| − ln|S|₊` for the coefficients `Z` of the straight lines the ends
    /// allow: a flat prior on the line itself, whatever basis carries it, which
    /// makes sizes comparable. With `S₋` the penalty without as many of its last
    /// coefficients, the principal-minor identity of a singular matrix makes this
    /// `2 ln(ξ_k − ξ_{k−1}) − ln|S₋|` for `1` and `x`, where `ξ` are the Greville
    /// abscissae, and `−ln|S₋|` for `1` alone.
    normalizer: f64,
}

impl SizeModel {
    fn new(
        curves: &[Rows],
        knots: &Array1<f64>,
        degree: usize,
        ends: &Ends,
    ) -> Result<Self, BasisError> {
        let curvature = BsplineRows::new(knots.view(), degree, 2)?;
        let (free, width) = (curvature.ncols(), curvature.support());
        let size = free - ends.lost[0] - ends.lost[1];
        let range = knots[free] - knots[degree];
        let grown = 2.0 * accumulation_growth(size);
        let mut seen = Vec::with_capacity(curves.len());
        let (mut at_one_place, mut apart, mut loose) = (0.0, 0.0, 0.0);
        let (mut heaviest, mut roots) = (0.0_f64, 0.0);
        // Without rows the prior of a curve is all there is, and it integrates to one.
        for rows in curves.iter().filter(|rows| rows.weight > 0.0) {
            if ends.lines == 2 {
                let own = grown * range * (rows.weight / rows.spread).sqrt();
                // Rounding is then as large as all that the rows say about a straight line.
                if own >= 1.0 {
                    at_one_place += 1.0;
                    // After the first of these rows only rounding is left of the others, and as a
                    // pivot it takes up what they miss.
                    apart += rows.response_spread;
                    continue;
                }
                loose += own;
            }
            heaviest = heaviest.max(rows.weight);
            roots += rows.weight.sqrt();
            seen.push(rows.seen.carried(size, |first, row| ends.restrict(first, free, row)));
        }

        // `(f″)²` has degree `2(degree − 2)` on a span, which this rule
        // integrates exactly.
        let (nodes, node_weights) = gauss_legendre(degree - 1);
        let mut bending = Triangle::zeros(size, width);
        let mut row = vec![0.0; width];
        for span in 0..free - degree {
            let (left, right) = (knots[span + degree], knots[span + degree + 1]);
            let (center, half) = (0.5 * (left + right), 0.5 * (right - left));
            for (node, weight) in nodes.iter().zip(&node_weights) {
                let first = curvature.row(center + half * node, &mut row);
                let first = ends.restrict(first, free, &mut row);
                bending.push(first, &mut row, 0.0, half * weight);
            }
        }

        let diagonals = seen.iter().flat_map(Triangle::diagonal);
        let seen_at_all = diagonals.filter(|&seen| seen > 0.0);
        let least_seen = seen_at_all.fold(f64::INFINITY, f64::min);
        let stiffest = bending.diagonal().into_iter().fold(0.0, f64::max);
        // On a range of length `L` a curve obeys `f(x)² ≤ (L³/48)∫(f″)²` without its
        // chord, and `f(x)² ≤ (L³/3)∫(f″)²` without its value at a flat end, so no
        // direction outweighs its penalty beyond the upper edge.
        let bound = if ends.lines == 2 { 48.0 } else { 3.0 };
        let reach = (range.powi(3) / bound).ln();
        let outweighed = reach + heaviest.ln();
        // The rotations keep each row up to its own rounding. That of a heavy row reaches
        // directions which only the penalty holds, and moves the penalty's trace by up to
        // `2γ exp(½(outweighed − ρ))`. At `hidden` this is one, summed over the curves.
        let hidden = reach + 2.0 * (grown * roots).ln();
        let last_step = (knots[free + degree - 1] - knots[free - 1]) / degree as f64;
        let lines = if ends.lines == 2 { 2.0 * last_step.ln() } else { 0.0 };
        let observations: f64 = curves.iter().map(|rows| rows.count).sum();
        let free_lines = (seen.len() * ends.lines) as f64 + at_one_place;
        let bounds = curves.first().map_or(Scale::PROFILED, |rows| rows.scale);
        Ok(Self {
            seen,
            at_one_place,
            apart,
            observations,
            noise: Noise { bounds, freedom: observations - free_lines },
            lines: ends.lines,
            domain: (
                ((least_seen / stiffest).ln() + log_gradient_resolution()).max(hidden),
                outweighed - log_gradient_resolution(),
            ),
            hidden,
            loose,
            normalizer: lines - bending.log_det(size - ends.lines),
            bending,
        })
    }

    /// The most by which rounding moves the penalty's trace at `rho`.
    fn rounding(&self, rho: f64) -> f64 {
        (0.5 * (self.hidden - rho)).exp() + self.loose
    }
}

impl SizeScore for SizeModel {
    fn range(&self) -> (f64, f64) {
        self.domain
    }

    fn penalty_rank(&self) -> f64 {
        (self.seen.len() * (self.bending.rhs.len() - self.lines)) as f64
    }

    fn observations(&self) -> f64 {
        self.observations
    }

    fn noise(&self) -> Noise {
        self.noise
    }

    fn evidences(&self, rhos: Lanes) -> Option<[Evidence; LANES]> {
        // No row then says anything of a bend.
        if self.seen.is_empty() {
            return None;
        }
        let size = self.bending.rhs.len();
        let bent = size - self.lines;
        let none = [0.0; LANES];
        let mut swept =
            Swept { log_det: none, penalized: none, misfit: [self.apart; LANES], bent: none };
        for seen in &self.seen {
            swept.add(&Sweep::run(seen, &self.bending, bent, rhos.map(f64::exp)));
        }
        let curves = self.seen.len() as f64;
        let at = |lane: usize| {
            let (rho, misfit) = (rhos[lane], swept.misfit[lane]);
            let scale = self.noise.scale(misfit);
            let prior = curves * (self.normalizer - bent as f64 * rho);
            let log_det = swept.log_det[lane] + prior;
            let value = 0.5 * (self.noise.cost(misfit) + log_det);
            (scale > 0.0 && value.is_finite()).then_some(Evidence {
                rho,
                value,
                log_det,
                penalized: swept.penalized[lane],
                rounding: self.rounding(rho),
                free: curves * size as f64 + self.at_one_place - swept.penalized[lane],
                bent: swept.bent[lane],
                scale,
                misfit,
            })
        };
        Some([at(0)?, at(1)?, at(2)?, at(3)?])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BSplineIdentifiability;
    use crate::smooth::{ByVariableSpec, FactorSmoothSpec};
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use gam_math::probability::standard_normal_quantile;
    use ndarray::{Array2, Axis, concatenate};

    const DEGREE: usize = 3;

    impl SizeModel {
        fn evidence(&self, rho: f64) -> Option<Evidence> {
            self.evidences([rho; LANES]).map(|[found, ..]| found)
        }
    }

    fn once_seen<'a>(
        response: ArrayView1<'a, f64>,
        weights: ArrayView1<'a, f64>,
        scale: Scale,
    ) -> WorkingData<'a> {
        WorkingData { response, weights, scale, copies: None }
    }

    fn covariate(rows: usize) -> Array1<f64> {
        Array1::from_shape_fn(rows, |i| (i as f64 + 0.5) / rows as f64)
    }

    fn knots(x: &Array1<f64>, size: usize) -> Array1<f64> {
        automatic_knot_vector(x.view(), size, BSplineKnotPlacement::Uniform, DEGREE).expect("knots")
    }

    fn model(x: &Array1<f64>, data: &WorkingData<'_>, size: usize) -> SizeModel {
        model_on(x, data, &knots(x, size), &Ends::new(Default::default()))
    }

    fn model_on(
        x: &Array1<f64>,
        data: &WorkingData<'_>,
        knots: &Array1<f64>,
        ends: &Ends,
    ) -> SizeModel {
        model_of(x.view(), data, &[x.len()], knots, ends)
    }

    fn model_of(
        x: ArrayView1<'_, f64>,
        data: &WorkingData<'_>,
        curves: &[usize],
        knots: &Array1<f64>,
        ends: &Ends,
    ) -> SizeModel {
        let rows = Rows::of_curves(x, data, curves, knots, DEGREE).expect("valid knots");
        SizeModel::new(&rows, knots, DEGREE, ends).expect("valid knots")
    }

    /// The size `basis` needs, after a look at the losses on the way to it.
    fn needed_size(
        basis: &SmoothBasisSpec,
        values: ArrayView2<'_, f64>,
        limit: usize,
        data: &WorkingData<'_>,
    ) -> Option<usize> {
        let needed = needed_internal_knots(basis, values, limit, data).expect("a valid basis")?;
        let falls = |pair: &[ScoredSize]| {
            pair[1].resolution.exceeds(&pair[0].resolution) && pair[0].loss > pair[1].loss
        };
        assert!(needed.sizes.windows(2).all(falls), "{needed:?}");
        let last = needed.sizes.last().expect("a chain has its first size");
        assert_eq!(last.loss, 0.0, "{needed:?}");
        last.resolution.scalar()
    }

    /// Three waves over the ranks of a skewed covariate need knots where its rows are. Waves of
    /// one length need them in its thin tail too, where far fewer even ones do.
    #[test]
    fn the_rows_choose_where_the_knots_go() {
        let turn = std::f64::consts::TAU;
        let rank = covariate(4000);
        let x = rank.mapv(|u| (1.2 * standard_normal_quantile(u).expect("a probability")).exp());
        let golden = 0.618_033_988_749_895;
        let noise = Array1::from_shape_fn(x.len(), |i| {
            0.3 * (turn * (golden * (i * i) as f64).fract()).sin()
        });
        let weights = Array1::ones(x.len());
        let mut basis = uniform_basis();
        if let SmoothBasisSpec::BSpline1D { spec, .. } = &mut basis
            && let BSplineKnotSpec::Automatic { placement, .. } = &mut spec.knotspec
        {
            *placement = BSplineKnotPlacement::Fullest;
        }
        let needed = |curve: Array1<f64>| {
            let response = curve + &noise;
            let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
            let values = x.view().insert_axis(Axis(1));
            let needed = needed_internal_knots(&basis, values, 639, &data).expect("a valid basis");
            needed.expect("an open B-spline").sizes.pop().expect("a size").resolution
        };
        let over_ranks = needed(rank.mapv(|u| (3.0 * turn * u).sin()));
        assert_eq!(over_ranks, AdaptiveResolution::InternalKnots(19));
        let in_the_tail = needed(x.mapv(|x| (0.25 * turn * x).sin()));
        assert_eq!(in_the_tail, AdaptiveResolution::EvenKnots(79));

        // A given number of knots stays, and the same two signals choose their places. A choice that
        // a refit has declined is not offered again.
        let places = |curve: Array1<f64>, knots: usize, limit: usize| {
            let mut basis = uniform_basis();
            if let SmoothBasisSpec::BSpline1D { spec, .. } = &mut basis {
                spec.knotspec = BSplineKnotSpec::Automatic {
                    num_internal_knots: knots,
                    placement: BSplineKnotPlacement::QuantileOrUniform,
                    adaptive: false,
                };
            }
            let response = curve + &noise;
            let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
            let values = x.view().insert_axis(Axis(1));
            let needed = needed_internal_knots(&basis, values, limit, &data).expect("a valid basis");
            let needed = needed.expect("an open B-spline");
            assert!(needed.certified && needed.sizes.last().is_some_and(|size| size.loss == 0.0));
            needed.sizes.into_iter().map(|size| size.resolution).collect::<Vec<_>>()
        };
        let over_ranks = || rank.mapv(|u| (3.0 * turn * u).sin());
        let in_the_tail = || x.mapv(|x| (0.25 * turn * x).sin());
        let [first, even] = [AdaptiveResolution::InternalKnots(79), AdaptiveResolution::EvenKnots(79)];
        assert_eq!(places(over_ranks(), 19, 19), [AdaptiveResolution::InternalKnots(19)]);
        assert_eq!(places(in_the_tail(), 79, 79), [first.clone(), even]);
        assert_eq!(places(in_the_tail(), 79, 78), [first]);
    }

    /// Every kind of pair of ends.
    fn all_ends() -> Vec<Ends> {
        use BSplineEndpointBoundaryCondition::{Anchored, Clamped, Free};
        let kinds = [Free, Clamped, Anchored { value: 0.0 }];
        let pairs = kinds.iter().flat_map(|&left| kinds.map(|right| (left, right)));
        pairs.map(|(left, right)| Ends::new(BSplineBoundaryConditions { left, right })).collect()
    }

    /// With all weight on the penalty every size fits the same straight line
    /// under the same prior, so their evidence is one number.
    #[test]
    fn the_straight_line_has_one_evidence_at_every_size() {
        let x = covariate(400);
        let response = x.mapv(|x| 1.0 + 2.0 * x + (40.0 * x).sin());
        let weights = x.mapv(|x| 1.0 + x);
        for scale in [Scale::PROFILED, Scale::known(1.0)] {
            let data = once_seen(response.view(), weights.view(), scale);
            for ends in all_ends() {
                let at_the_line = |size: usize| {
                    let model = model_on(&x, &data, &knots(&x, size), &ends);
                    model.evidence(model.domain.1).expect("a scale").value
                };
                let first = at_the_line(8);
                for size in [17, 35, 71, 143, 287] {
                    let (value, lost) = (at_the_line(size), ends.lost);
                    let near = (value - first).abs() < 1e-5;
                    assert!(near, "ends {lost:?}, {size} knots: {value} against {first}");
                }
            }
        }
    }

    /// The rotations and recurrences against dense matrices and the definition
    /// of the evidence, for every kind of ends.
    #[test]
    fn the_evidence_is_its_definition() {
        let x = covariate(400);
        let response = x.mapv(|x| (9.0 * x).sin() + 0.1 * (7919.0 * x).cos());
        let weights = x.mapv(|x| 1.0 + x);
        let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
        let (knots, rho) = (knots(&x, 8), -3.0_f64);
        let rows = |order| BsplineRows::new(knots.view(), DEGREE, order).expect("valid knots");
        let (basis, curvature) = (rows(0), rows(2));
        let free = basis.ncols();
        let all_rows = basis.dense(x.view());
        let mut full_penalty = Array2::<f64>::zeros((free, free));
        let (nodes, node_weights) = gauss_legendre(4);
        for span in DEGREE..free {
            let half = 0.5 * (knots[span + 1] - knots[span]);
            for (node, weight) in nodes.iter().zip(&node_weights) {
                let bend = curvature.dense(ndarray::aview1(&[knots[span] + half * (1.0 + node)]));
                full_penalty += &(bend.t().dot(&bend) * (half * weight));
            }
        }
        let greville = Array1::from_shape_fn(free, |i| {
            knots.slice(s![i + 1..=i + DEGREE]).sum() / DEGREE as f64
        });
        for ends in all_ends() {
            let ([left, right], lines) = (ends.lost, ends.lines);
            let size = free - left - right;
            // Free coefficient `i` is the kept one `i − left`, a flat end repeats
            // its neighbour, and one that is flat at zero is zero.
            let kept = Array2::from_shape_fn((free, size), |(i, j)| {
                let same = i == j + left
                    || (left == 1 && i == 0 && j == 0)
                    || (right == 1 && i + 1 == free && j + 1 == size);
                f64::from(same)
            });
            let design = all_rows.dot(&kept);
            let penalty = kept.t().dot(&full_penalty).dot(&kept);
            let weighted = &design * &weights.view().insert_axis(Axis(1));
            let system = weighted.t().dot(&design) + &(&penalty * rho.exp());
            let (spectrum, vectors) = system.eigh(Side::Lower).expect("a finite system");
            let inverse = (&vectors / &spectrum).dot(&vectors.t());
            let beta = inverse.dot(&weighted.t().dot(&response));
            let residual = &response - &design.dot(&beta);
            let roughness = beta.dot(&penalty.dot(&beta));
            let freedom = (x.len() - lines) as f64;
            let misfit = (&residual * &residual * &weights).sum() + rho.exp() * roughness;
            let scale = misfit / freedom;
            let line = match lines {
                2 => size as f64 * greville.dot(&greville) - greville.sum().powi(2),
                1 => size as f64,
                _ => 1.0,
            };
            let stiffness = penalty.eigh(Side::Lower).expect("a finite penalty").0;
            let value = 0.5
                * (freedom * (scale.ln() + 1.0) + spectrum.mapv(f64::ln).sum()
                    - (size - lines) as f64 * rho
                    - stiffness.slice(s![lines..]).mapv(f64::ln).sum()
                    + line.ln());

            let found = model_on(&x, &data, &knots, &ends).evidence(rho).expect("a scale");
            let penalized = rho.exp() * (&inverse * &penalty).sum();
            for (name, found, defined) in [
                ("value", found.value, value),
                ("penalized", found.penalized, penalized),
                ("bent", found.bent, rho.exp() * roughness),
                ("scale", found.scale, scale),
            ] {
                let near = (found - defined).abs() < 1e-8 * (1.0 + defined.abs());
                assert!(near, "ends {:?}, {name}: {found} against {defined}", ends.lost);
            }
        }
    }

    /// The rows read for the largest size of a chain say the same about its smaller sizes as
    /// when they are read for each of them, on the knots of every placement.
    #[test]
    fn a_chain_reads_its_rows_once() {
        let x = covariate(3000).mapv(|x| x * x);
        let response = x.mapv(|x| (30.0 * x).sin());
        let weights = x.mapv(|x| 1.0 + x);
        let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
        let ends = Ends::new(Default::default());
        for placement in [
            BSplineKnotPlacement::Uniform,
            BSplineKnotPlacement::Quantile,
            BSplineKnotPlacement::Fullest,
        ] {
            let lay = |size| {
                automatic_knot_vector(x.view(), size, placement, DEGREE).expect("valid knots")
            };
            let mut finer = lay(639);
            let mut rows = Rows::read(x.view(), &data, &finer, DEGREE).expect("valid knots");
            for size in [319, 159, 79, 39, 19, 9] {
                let knots = lay(size);
                rows = rows.coarsened(&finer, &knots);
                let once = SizeModel::new(std::slice::from_ref(&rows), &knots, DEGREE, &ends);
                let once = once.expect("valid knots");
                let apart = model_on(&x, &data, &knots, &ends);
                assert_eq!(once.domain.1, apart.domain.1);
                for rho in [-20.0, -9.0, 0.0] {
                    let [once, apart] =
                        [&once, &apart].map(|model| model.evidence(rho).expect("a scale"));
                    for (name, once, apart) in [
                        ("value", once.value, apart.value),
                        ("penalized", once.penalized, apart.penalized),
                        ("bent", once.bent, apart.bent),
                    ] {
                        let near = (once - apart).abs() < 1e-7 * (1.0 + apart.abs());
                        assert!(near, "{placement:?}, {size}, {name}: {once} against {apart}");
                    }
                }
                finer = knots;
            }
        }
    }

    /// No value between two places is below the bound of their cell, wide or narrow.
    #[test]
    fn the_evidence_stays_above_the_floor_of_its_cell() {
        let x = covariate(400);
        let weights = Array1::ones(x.len());
        for (frequency, scale) in [
            (0.0, Scale::PROFILED),
            (9.0, Scale::PROFILED),
            (60.0, Scale::known(0.05)),
            (9.0, Scale::known(1.0)),
            // The profiled scale falls below this bound where the curve follows the wave.
            (60.0, Scale::at_least(0.1)),
            // And above the second of these where the curve misses it.
            (60.0, Scale::between(0.1, 0.3)),
        ] {
            let response = x.mapv(|x| (frequency * x).sin() + 0.3 * (7919.0 * x).cos());
            let data = once_seen(response.view(), weights.view(), scale);
            for size in [9, 79, 319] {
                let model = model(&x, &data, size);
                let (low, high) = model.domain;
                let step = (high - low) / 512.0;
                let scanned: Vec<Evidence> = (0..=512)
                    .map(|i| model.evidence(low + step * f64::from(i)).expect("a scale"))
                    .collect();
                for cells in [1, 4, 32, 128] {
                    let width = 512 / cells;
                    for cell in scanned.windows(width + 1).step_by(width) {
                        let values = cell.iter().map(|at| at.value);
                        let least = values.fold(f64::INFINITY, f64::min);
                        let floor = model.floor(&cell[0], &cell[width]);
                        let above = least >= floor - 1e-9 * (1.0 + floor.abs());
                        assert!(above, "{size} knots, {cells} cells: {least} below {floor}");
                    }
                }
            }
        }
    }

    /// Rows that vary more than their weights say ask for no larger size if the scale may
    /// exceed the known one, and a wave below that noise still gets its size.
    #[test]
    fn extra_variance_asks_for_no_larger_size() {
        let x = covariate(400);
        let weights = Array1::ones(x.len());
        let values = x.view().insert_axis(Axis(1));
        let needs = |frequency: f64, spread: f64, scale: Scale| {
            let response =
                Array1::from_shape_fn(400, |i| 2.0 * (frequency * x[i]).sin() + spread * noise(i));
            let data = once_seen(response.view(), weights.view(), scale);
            needed_size(&uniform_basis(), values, 159, &data).expect("a basis it covers")
        };
        let (known, counts) = (Scale::known(1.0), Scale::at_least(1.0));
        let deviation = Array1::from_shape_fn(400, noise).std(1.0);
        let (wide, narrow) = (3.0 / deviation, 0.3 / deviation);
        assert!(needs(3.0, wide, known) > needs(3.0, wide, counts));
        assert_eq!(needs(3.0, wide, counts), needs(3.0, wide, Scale::PROFILED));
        assert!(needs(60.0, wide, counts) > needs(3.0, wide, counts));
        assert_eq!(needs(60.0, narrow, counts), needs(60.0, narrow, known));
    }

    /// With a known scale the evidences of several curves add up. Rows at one place add only
    /// what they miss of their mean, and rows without weight nothing.
    #[test]
    fn the_evidence_of_several_curves_is_the_sum_of_theirs() {
        let curves = [200, 90, 30, 5, 4];
        let place = |count: usize| Array1::from_elem(count, 0.3);
        let columns = [covariate(200), covariate(90), covariate(30), place(5), covariate(4)];
        let x = concatenate(Axis(0), &columns.each_ref().map(|column| column.view()));
        let x = x.expect("columns of numbers");
        let response = Array1::from_shape_fn(x.len(), |i| (9.0 * x[i]).sin() + noise(i));
        let weights = Array1::from_shape_fn(x.len(), |i| if i < 325 { 1.0 + x[i] } else { 0.0 });
        let (ends, knots, rho) = (Ends::new(Default::default()), knots(&x, 17), -4.0);
        let model = |rows: std::ops::Range<usize>, curves: &[usize], scale: Scale| {
            let own = s![rows];
            let (response, weights) = (response.slice(own), weights.slice(own));
            let data = once_seen(response, weights, scale);
            model_of(x.slice(own), &data, curves, &knots, &ends)
        };
        let together = model(0..329, &curves, Scale::known(1.0));
        let together = together.evidence(rho).expect("an evidence");
        let each = [0..200, 200..290, 290..320].map(|rows| {
            let count = rows.len();
            model(rows, &[count], Scale::known(1.0)).evidence(rho).expect("an evidence")
        });
        let sum = |part: fn(&Evidence) -> f64| each.iter().map(part).sum::<f64>();
        let there = response.slice(s![320..325]);
        let apart = 1.3 * (&there - there.sum() / 5.0).mapv(|missed| missed * missed).sum();
        let misfit = sum(|one| one.misfit) + apart;
        let profiled = model(0..329, &curves, Scale::PROFILED).evidence(rho).expect("an evidence");
        for (name, found, expected) in [
            ("value", together.value, sum(|one| one.value) + 0.5 * apart),
            ("penalized", together.penalized, sum(|one| one.penalized)),
            ("free", together.free, sum(|one| one.free) + 1.0),
            ("bent", together.bent, sum(|one| one.bent)),
            ("misfit", together.misfit, misfit),
            ("scale", profiled.scale, misfit / f64::from(325 - 3 * 2 - 1)),
        ] {
            let near = (found - expected).abs() < 1e-9 * (1.0 + expected.abs());
            assert!(near, "{name}: {found} against {expected}");
        }
    }

    /// The search meets the lowest value a fine scan of `ρ` finds.
    #[test]
    fn the_search_finds_the_global_optimum() {
        let x = covariate(400);
        let weights = Array1::ones(x.len());
        for frequency in [0.0, 3.0, 60.0] {
            let response = x.mapv(|x| (frequency * x).sin() + 0.3 * (7919.0 * x).cos());
            let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
            let model = model(&x, &data, 35);
            let (low, high) = model.domain;
            let scanned = (0..=4000)
                .filter_map(|i| model.evidence(low + (high - low) * f64::from(i) / 4000.0))
                .fold(f64::INFINITY, |least, point| least.min(point.value));
            let found = model.best_evidence().expect("a scale").value;
            assert!(found <= scanned + 0.5 / 400.0, "frequency {frequency}: {found} above {scanned}");
        }
    }

    /// One event in 50 rows and a curve that falls away from it: the farthest weigh
    /// `1e-12` or `1e-32`, and most curves are nearly unseen. The penalty's trace stays
    /// one there, and the search ends after a few places. Taken as `size − tr((G + λS)⁻¹G)`
    /// it was rounding of any size, no cell could be dropped, and their number doubled
    /// until the memory was full.
    #[test]
    fn the_search_ends_where_most_rows_weigh_nothing() {
        let x = covariate(50);
        for steepness in [1.2, 3.0] {
            let eta = Array1::from_shape_fn(50, |i| 2.0 - steepness * (i as f64 - 25.0).abs());
            let mean = eta.mapv(|eta: f64| (1.0 + (-eta).exp()).recip());
            let weights = mean.mapv(|mean| mean * (1.0 - mean));
            let events = Array1::from_shape_fn(50, |i| f64::from(i == 25));
            let response = &eta + &((&events - &mean) / &weights);
            let data = once_seen(response.view(), weights.view(), Scale::known(1.0));
            for size in [9, 19, 39] {
                let model = model(&x, &data, size);
                let (low, high) = model.domain;
                let rank = model.penalty_rank();
                let scanned: Vec<Evidence> = (0..=400)
                    .map(|i| low + (high - low) * f64::from(i) / 400.0)
                    .map(|rho| model.evidence(rho).expect("an evidence"))
                    .collect();
                for pair in scanned.windows(2) {
                    let (now, next) = (pair[0].penalized, pair[1].penalized);
                    let rounding = 2.0 * model.rounding(pair[0].rho) + 1e-12 * rank;
                    let grows = next >= now - rounding && next <= rank + rounding;
                    assert!(grows, "{size} knots, {steepness}: {now} then {next} of {rank}");
                }
                let least = scanned.iter().fold(f64::INFINITY, |least, at| least.min(at.value));
                let (points, best) = model.search().expect("an evidence");
                let (count, found) = (points.len(), points[best].value);
                eprintln!("{size} knots, steepness {steepness}: {count} places");
                assert!(count < 2000, "{size} knots, {steepness}: {count} places");
                assert!(found <= least + model.resolution(), "{found} above {least}");
            }
        }
    }

    /// One far row stretches the range, and nine tenths of the functions see nothing. The
    /// more rows, the finer the resolution: what keeps the search short is that the bounds
    /// follow the slope, not that they are finite.
    #[test]
    fn the_search_stays_short_beside_many_empty_functions() {
        for rows in [6_000, 100_000] {
            let mut x = covariate(rows);
            x[rows - 1] = 10.0;
            let response = Array1::from_shape_fn(rows, |i| tone(20.0 * x[i]) + noise(i));
            let weights = Array1::ones(rows);
            let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
            for size in [79, 639] {
                let (points, _) = model(&x, &data, size).search().expect("an evidence");
                eprintln!("{rows} rows, {size} knots: {} places", points.len());
                assert!(points.len() < 2000, "{rows} rows, {size} knots: {}", points.len());
            }
        }
    }

    /// Rows that all weigh nothing but one do not even place a straight line. No size is
    /// certified then, and with a second such row far away every size is.
    #[test]
    fn a_size_is_certified_only_where_the_rows_place_a_line() {
        let x = covariate(50);
        let response = x.mapv(|x| 1.0 + x);
        let certified = |heavy: &[usize]| {
            let weights = Array1::from_shape_fn(50, |i| f64::from(heavy.contains(&i)));
            let data = once_seen(response.view(), weights.view(), Scale::known(1.0));
            let values = x.view().insert_axis(Axis(1));
            let needed = needed_internal_knots(&uniform_basis(), values, 40, &data);
            needed.expect("a valid basis").expect("a basis it covers").certified
        };
        assert!(!certified(&[25]));
        assert!(certified(&[5, 40]));
    }

    fn uniform_basis() -> SmoothBasisSpec {
        SmoothBasisSpec::BSpline1D {
            feature_col: 0,
            spec: BSplineBasisSpec {
                degree: DEGREE,
                penalty_order: 2,
                knotspec: BSplineKnotSpec::Automatic {
                    num_internal_knots: 9,
                    placement: BSplineKnotPlacement::Uniform,
                    adaptive: true,
                },
                double_penalty: false,
                identifiability: BSplineIdentifiability::None,
                boundary: OneDimensionalBoundary::Open,
                boundary_conditions: Default::default(),
            },
        }
    }

    /// Cubic splines with spacing `h` miss `sin ωx` by about `1.4(ωh/2π)⁴` of its
    /// size: 1.4 % at 19 internal knots, 0.09 % at 39 and 0.006 % at 79. Every
    /// larger size has a better evidence still, up to the limit.
    #[test]
    fn a_curve_without_noise_stops_at_a_thousandth_of_its_spread() {
        let x = covariate(400);
        let (response, weights) = (x.mapv(|x| (40.0 * x).sin()), Array1::ones(x.len()));
        let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
        let values = x.view().insert_axis(Axis(1));
        let needed = needed_size(&uniform_basis(), values, 350, &data);
        assert!(needed.is_some_and(|needed| [39, 79].contains(&needed)), "{needed:?}");
    }

    /// 200 cycles over the range in noise of a third of their power: no size below
    /// two knots per cycle shows a gain, and the line's evidence there has to stay
    /// exact for the search to get past them. The second time one far row
    /// stretches the range, and most functions of every size see nothing.
    #[test]
    fn a_tone_far_beyond_the_first_size_is_found() {
        for range in [1.0, 10.0] {
            let mut x = covariate(6000);
            x[5999] = range;
            let response =
                Array1::from_shape_fn(x.len(), |i| tone(200.0 * x[i] / range) + noise(i));
            let weights = Array1::ones(x.len());
            let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
            let values = x.view().insert_axis(Axis(1));
            let needed = needed_size(&uniform_basis(), values, 700, &data);
            assert!(needed.is_some_and(|needed| needed >= 400), "range {range}: {needed:?}");
        }
    }

    fn tone(turns: f64) -> f64 {
        (std::f64::consts::TAU * turns).sin()
    }

    fn noise(row: usize) -> f64 {
        0.85 * tone(0.618_033_988_749_895 * (row * row) as f64)
    }

    /// A level of a factor is sized on its own rows, and a numeric `by=` on the
    /// curve it multiplies, wherever it changes its sign.
    #[test]
    fn a_by_variable_sizes_the_curve_it_multiplies() {
        let x = covariate(6000);
        let values = Array2::from_shape_fn((x.len(), 3), |(i, column)| match column {
            0 => x[i],
            1 => (i % 2) as f64,
            _ => [-1.5, 0.5, 1.0][i % 3],
        });
        let weights = Array1::ones(x.len());
        let needed = |by_col: usize, by: ByVariableSpec, truth: &dyn Fn(usize) -> f64| {
            let basis = SmoothBasisSpec::ByVariable { inner: Box::new(uniform_basis()), by_col, by };
            let response = Array1::from_shape_fn(x.len(), |i| truth(i) + noise(i));
            let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
            needed_size(&basis, values.view(), 700, &data)
        };
        let level = |value: f64| ByVariableSpec::Level {
            value_bits: value.to_bits(),
            label: value.to_string(),
        };
        let by_level = |i: usize| if i % 2 == 1 { tone(100.0 * x[i]) } else { 2.0 * x[i] };
        let line = needed(1, level(0.0), &by_level);
        assert!(line.is_some_and(|line| line < 80), "a level with a straight line: {line:?}");
        let wave = needed(1, level(1.0), &by_level);
        assert!(wave.is_some_and(|wave| wave >= 200), "a level with a fast wave: {wave:?}");
        let by_value = |i: usize| values[[i, 2]] * tone(100.0 * x[i]);
        let wave = needed(2, ByVariableSpec::Numeric, &by_value);
        assert!(wave.is_some_and(|wave| wave >= 200), "a fast wave times a number: {wave:?}");
    }

    /// A row counts as often as it was seen, in each level of a factor by the numbers of its own
    /// rows.
    #[test]
    fn a_row_seen_several_times_counts_as_its_copies() {
        let x = covariate(800);
        let deviation = Array1::from_shape_fn(800, noise).std(1.0);
        let sizes = |rows: Vec<usize>, seen: [f64; 2], level: f64| {
            let values = Array2::from_shape_fn((rows.len(), 2), |(at, column)| {
                if column == 0 { x[rows[at]] } else { (rows[at] % 2) as f64 }
            });
            let response = Array1::from_shape_fn(rows.len(), |at| {
                2.0 * (60.0 * x[rows[at]]).sin() + 3.0 * noise(rows[at]) / deviation
            });
            let copies = Array1::from_shape_fn(rows.len(), |at| seen[rows[at] % 2]);
            let data = WorkingData {
                response: response.view(),
                weights: copies.view(),
                scale: Scale::at_least(1.0),
                copies: Some(copies.view()),
            };
            let by =
                ByVariableSpec::Level { value_bits: level.to_bits(), label: level.to_string() };
            let basis =
                SmoothBasisSpec::ByVariable { inner: Box::new(uniform_basis()), by_col: 1, by };
            let needed = needed_internal_knots(&basis, values.view(), 159, &data);
            needed.expect("a valid basis").expect("an open B-spline").sizes
        };
        for level in [0.0, 1.0] {
            let seen = sizes((0..800).collect(), [1.0, 9.0], level);
            let written_out = |row: usize| std::iter::repeat_n(row, [1, 9][row % 2]);
            let copies = sizes((0..800).flat_map(written_out).collect(), [1.0; 2], level);
            assert_eq!(seen.len(), copies.len(), "{seen:?} and {copies:?}");
            for (one, other) in seen.iter().zip(&copies) {
                assert_eq!(one.resolution, other.resolution);
                assert!((one.loss - other.loss).abs() < 0.01, "{one:?} and {other:?}");
            }
        }
    }

    /// The groups of an `fs` smooth get one size, the one that the curve of either needs. An
    /// `sz` smooth has a strength for each level, which one search does not find.
    #[test]
    fn a_curve_for_each_group_is_sized_by_all_groups() {
        let x = covariate(6000);
        let values = Array2::from_shape_fn((x.len(), 2), |(i, column)| match column {
            0 => x[i],
            _ => (i % 2) as f64,
        });
        let weights = Array1::ones(x.len());
        let needed = |flavour: FactorSmoothFlavour, truth: &dyn Fn(usize) -> f64| {
            let SmoothBasisSpec::BSpline1D { spec: mut marginal, .. } = uniform_basis() else {
                return None;
            };
            marginal.knotspec =
                BSplineKnotSpec::Generate { data_range: (x[0], x[5999]), num_internal_knots: 9 };
            marginal.double_penalty = true;
            let spec = FactorSmoothSpec {
                feature_col: 0,
                group_col: 1,
                marginal,
                flavour,
                group_frozen_levels: None,
                adaptive: true,
            };
            let basis = SmoothBasisSpec::FactorSmooth { spec };
            let response = Array1::from_shape_fn(x.len(), |i| truth(i) + noise(i));
            let data = once_seen(response.view(), weights.view(), Scale::PROFILED);
            needed_size(&basis, values.view(), 700, &data)
        };
        let lines = |i: usize| if i % 2 == 0 { 3.0 - x[i] } else { 2.0 * x[i] };
        let calm = needed(FactorSmoothFlavour::Fs, &lines);
        assert!(calm.is_some_and(|calm| calm < 80), "two straight lines: {calm:?}");
        let one_waves = |i: usize| if i % 2 == 0 { 3.0 - x[i] } else { tone(100.0 * x[i]) };
        let wave = needed(FactorSmoothFlavour::Fs, &one_waves);
        assert!(wave.is_some_and(|wave| wave >= 200), "a line and a fast wave: {wave:?}");
        assert_eq!(needed(FactorSmoothFlavour::Sz, &one_waves), None);
    }
}
