//! The size a one-dimensional B-spline smooth needs, read from the working
//! model of a converged fit.
//!
//! Around a converged fit a smooth `f` sees Gaussian data: its partial working
//! response `z = f̂ + (y* − η̂)` with the working weights `W`. The penalty
//! `λ∫(f″)²` is a functional of the curve, so every size of the term's nested
//! chain poses the same prior to those data, and a size's restricted
//! likelihood says how much of the signal its span can carry. The rows are
//! banded, so one size costs `O(n)` once and `O(k)` per `λ`, and every size is
//! scored, not only the next one: a tone no small span resolves shows no gain at
//! all until the span that resolves it. A function no row sees costs a size
//! nothing: it adds `ρ` to `ln|G + λS|`, which the rank of `S` takes away again.
//!
//! The curves of an `fs` smooth, one for each group, share their knots and `λ` and no
//! row, so their evidences add up. The spreads of the groups' levels and slopes are left
//! out: they say nothing of the bends that a size adds.

use super::size_score::{Evidence, Scale, SizeScore};
use super::{AdaptiveResolution, FactorSmoothFlavour, SmoothBasisSpec};
use crate::basis::{
    BSplineBoundaryConditions, BSplineEndpointBoundaryCondition, BSplineKnotPlacement,
    BSplineKnotSpec, BandedRows, BasisError, BsplineRows, OneDimensionalBoundary,
    automatic_knot_vector, refined_internal_knots,
};
use gam_math::roundoff::accumulation_growth;
use gam_math::special::gauss_legendre;
use gam_problem::log_gradient_resolution;
use ndarray::{Array1, ArrayView1, ArrayView2, Axis, Zip, s};
use rayon::prelude::*;

/// The working data of one smooth.
pub struct WorkingData<'a> {
    pub response: ArrayView1<'a, f64>,
    pub weights: ArrayView1<'a, f64>,
    pub scale: Scale,
}

impl WorkingData<'_> {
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

/// The sizes of `basis` for `data`, from the one it has to the one it needs: the
/// smallest size of its nested chain, up to `limit`, that meets the data
/// ([`WorkingData::is_met_by`]) or whose evidence no other size betters by more
/// than its criterion resolves.
///
/// `None` for a basis this score does not cover: it needs one automatically
/// sized open B-spline of one column under `∫(f″)²`, that times a `by=` variable, or
/// one such curve for each group (`fs`), with no end fixed at a value other than zero
/// and at least one internal knot for every coefficient its ends take away. It knows
/// nothing of a shape constraint; the refit at the size decides.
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
        let data =
            WorkingData { response: response.view(), weights: weights.view(), scale: data.scale };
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
    let (num_internal_knots, placement, laid_over) = match &spec.knotspec {
        BSplineKnotSpec::Automatic { num_internal_knots, placement, .. } => {
            (*num_internal_knots, *placement, x.to_owned())
        }
        BSplineKnotSpec::Generate { num_internal_knots, data_range: (low, high) } => {
            (*num_internal_knots, BSplineKnotPlacement::Uniform, Array1::from(vec![*low, *high]))
        }
        _ => return Ok(None),
    };
    let open = matches!(spec.boundary, OneDimensionalBoundary::Open)
        && !spec.boundary_conditions.has_nonzero_anchor();
    let ends = Ends::new(spec.boundary_conditions);
    let enough = num_internal_knots >= ends.lost[0] + ends.lost[1];
    if spec.penalty_order != 2 || spec.degree < 2 || !open || !enough {
        return Ok(None);
    }
    let group = |row: usize| {
        group_col.map_or(0, |column| gam_data::canonical_level_bits(values[[row, column]]))
    };
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| group(a).cmp(&group(b)).then(x[a].total_cmp(&x[b])));
    let same = |a: &usize, b: &usize| group(*a) == group(*b);
    let curves: Vec<usize> = order.chunk_by(same).map(<[usize]>::len).collect();
    let sorted = |column: ArrayView1<'_, f64>| column.select(Axis(0), &order);
    let (x, response, weights) = (sorted(x), sorted(data.response), sorted(data.weights));
    let data =
        WorkingData { response: response.view(), weights: weights.view(), scale: data.scale };
    let next = |&size: &usize| Some(refined_internal_knots(size)).filter(|&next| next <= limit);
    let sizes: Vec<usize> = std::iter::successors(Some(num_internal_knots), next).collect();
    let optima = sizes
        .par_iter()
        .map(|&size| {
            let knots = automatic_knot_vector(laid_over.view(), size, placement, spec.degree)?;
            let model = SizeModel::new(&x, &data, &curves, &knots, spec.degree, &ends)?;
            let best = model.best_evidence();
            let scored = |best: Evidence| {
                let clear = model.rounding(best.rho) < 1.0;
                (best, model.resolution(), data.is_met_by(best.misfit), clear)
            };
            Ok(best.map(scored))
        })
        .collect::<Vec<Result<_, BasisError>>>();
    let mut scored = Vec::with_capacity(sizes.len());
    let mut all_compared = true;
    for optimum in optima {
        match optimum {
            Ok(Some(optimum)) => scored.push(optimum),
            // Without a finite evidence the larger sizes are not known to be no better.
            Ok(None) => {
                all_compared = false;
                break;
            }
            Err(error) if scored.is_empty() => return Err(error),
            // The chain ends with the largest size these rows can carry.
            Err(_) => break,
        }
    }
    let bars = scored.iter().map(|(best, resolution, ..)| best.value + resolution);
    let bar = bars.fold(f64::INFINITY, f64::min);
    let enough = |(best, _, met, _): &(Evidence, f64, bool, bool)| *met || best.value <= bar;
    let Some(needed) = scored.iter().position(enough) else {
        let resolution = AdaptiveResolution::InternalKnots(sizes[0]);
        let size = ScoredSize { resolution, log_strength: f64::NAN, loss: 0.0 };
        return Ok(Some(NeededSizes { sizes: vec![size], edf: 0.0, certified: false }));
    };
    let mut choices: Vec<ScoredSize> = Vec::new();
    for (&internal_knots, (best, ..)) in sizes.iter().zip(&scored[..=needed]) {
        let loss = (best.value - scored[needed].0.value).max(0.0);
        if choices.last().is_none_or(|smaller| loss < smaller.loss) {
            let resolution = AdaptiveResolution::InternalKnots(internal_knots);
            choices.push(ScoredSize { resolution, log_strength: best.rho, loss });
        }
    }
    Ok(Some(NeededSizes {
        sizes: choices,
        edf: scored[0].0.free,
        certified: scored[needed].2 || (all_compared && scored[needed].3),
    }))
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

/// Rows rotated one at a time into an upper triangle `R`, so that `RᵀR` is the
/// sum of their squares. That sum itself is never formed: `G + λS` loses `G` to
/// rounding long before `λ` turns the curve into its straight line.
struct Triangle {
    /// The entries a row has from its diagonal on.
    width: usize,
    /// `R`, row after row.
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

    /// Add a row whose nonzero stretch `entries` starts at column `first`, and
    /// leave `entries` zero. Rows come in the order of `first`, so the triangle
    /// holds nothing right of this stretch and `width` rotations use the row up.
    fn push(&mut self, first: usize, entries: &mut [f64], mut response: f64) {
        let width = self.width;
        let rows = self.band[first * width..].chunks_exact_mut(width);
        for (kept, rhs) in rows.zip(&mut self.rhs[first..]).take(width) {
            let lead = entries[0];
            // Below this the square loses digits, and the entry is nothing
            // beside the rounding of any other.
            if lead * lead >= f64::MIN_POSITIVE {
                let length = (kept[0] * kept[0] + lead * lead).sqrt();
                let (cos, sin) = (kept[0] / length, lead / length);
                let rotate = |kept: &mut f64, entry: &mut f64| {
                    (*kept, *entry) = (cos * *kept + sin * *entry, cos * *entry - sin * *kept);
                };
                kept.iter_mut().zip(&mut *entries).for_each(|(kept, entry)| rotate(kept, entry));
                rotate(rhs, &mut response);
            }
            entries.copy_within(1.., 0);
            entries[width - 1] = 0.0;
        }
        self.misfit += response * response;
    }

    /// `ln` of the determinant of the leading `size` rows and columns of `RᵀR`.
    fn log_det(&self, size: usize) -> f64 {
        2.0 * self.band.chunks_exact(self.width).take(size).map(|row| row[0].ln()).sum::<f64>()
    }

    /// The diagonal of `RᵀR`.
    fn diagonal(&self) -> Vec<f64> {
        let mut diagonal = vec![0.0; self.rhs.len()];
        for (row, entries) in self.band.chunks_exact(self.width).enumerate() {
            let sums = diagonal[row..].iter_mut().zip(entries);
            sums.for_each(|(sum, entry)| *sum += entry * entry);
        }
        diagonal
    }

    /// `R⁻¹` times the rotated responses.
    fn solve(&self) -> Vec<f64> {
        let mut x = self.rhs.clone();
        for i in (0..x.len()).rev() {
            let row = self.row(i);
            let known: f64 = row[1..].iter().zip(&x[i + 1..]).map(|(entry, x)| entry * x).sum();
            x[i] = (x[i] - known) / row[0];
        }
        x
    }

    /// `‖AR⁻¹‖²` for the first `count` rows `A` of the triangle `rows`.
    ///
    /// The coefficients `R⁻¹ε` of independent unit `ε` follow from the last one up,
    /// each from the `width − 1` after it, and `after` is a root of their covariance.
    /// So this is a sum of squares. `(RᵀR)⁻¹` itself would lose every digit once the
    /// condition of `RᵀR` reaches that of the arithmetic, and `R` has only its root.
    fn squares_through_inverse(&self, rows: &Triangle, count: usize) -> f64 {
        let width = self.width;
        let mut after = Self::zeros(width - 1, width - 1);
        let mut from_here = Self::zeros(width - 1, width - 1);
        let mut way = vec![0.0; width];
        let mut squares = 0.0;
        let along = |entries: &[f64], way: &[f64]| -> f64 {
            entries.iter().zip(way).map(|(entry, way)| entry * way).sum()
        };
        for row in (0..self.rhs.len()).rev() {
            let entries = self.row(row);
            from_here.band.fill(0.0);
            // What one source of the later coefficients does to those from here on,
            // and last what the source of this one does.
            for source in 0..width {
                way.fill(0.0);
                if source + 1 < width {
                    way[source + 1..].copy_from_slice(&after.row(source)[..width - 1 - source]);
                    way[0] = -along(entries, &way) / entries[0];
                } else {
                    way[0] = entries[0].recip();
                }
                if row < count {
                    squares += along(rows.row(row), &way).powi(2);
                }
                from_here.push(0, &mut way[..width - 1], 0.0);
            }
            std::mem::swap(&mut after, &mut from_here);
        }
        squares
    }
}

/// One size of a chain against the working data.
struct SizeModel {
    /// For each curve its weighted rows `W^½B` with their responses, a root of
    /// `G = BᵀWB`.
    seen: Vec<Triangle>,
    /// A root of the penalty of one curve. Its last two rows are zero but for rounding,
    /// the straight lines being free, and are left out.
    bending: Triangle,
    /// The curves whose rows are all at one place. Each is free to meet their mean there,
    /// so they say nothing of a bend, only of the noise.
    at_one_place: f64,
    /// The weighted squares by which those rows miss their means.
    apart: f64,
    /// The rows that carry weight.
    observations: f64,
    bounds: Scale,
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
    /// `curves` counts the rows of each curve. They follow each other, and `x` ascends
    /// within each.
    fn new(
        x: &Array1<f64>,
        data: &WorkingData<'_>,
        curves: &[usize],
        knots: &Array1<f64>,
        degree: usize,
        ends: &Ends,
    ) -> Result<Self, BasisError> {
        let basis = BsplineRows::new(knots.view(), degree, 0)?;
        let curvature = BsplineRows::new(knots.view(), degree, 2)?;
        let (free, width) = (basis.ncols(), basis.support());
        let size = free - ends.lost[0] - ends.lost[1];
        let evaluate = |rows: &BsplineRows<'_>, at: f64, scale: f64, row: &mut [f64]| {
            let first = rows.row(at, row);
            row.iter_mut().for_each(|value| *value *= scale);
            ends.restrict(first, free, row)
        };
        let mut row = vec![0.0; width];

        let range = knots[free] - knots[degree];
        let grown = 2.0 * accumulation_growth(size);
        let mut seen = Vec::with_capacity(curves.len());
        let (mut at_one_place, mut apart, mut loose) = (0.0, 0.0, 0.0);
        let (mut heaviest, mut roots) = (0.0_f64, 0.0);
        let mut end = 0;
        for rows in curves {
            let own = s![end..end + rows];
            end += rows;
            let (x, response) = (x.slice(own), data.response.slice(own));
            let weights = data.weights.slice(own);
            let weight = weights.sum();
            // Without rows the prior of a curve is all there is, and it integrates to one.
            if weight <= 0.0 {
                continue;
            }
            let spread = |values: ArrayView1<'_, f64>| -> f64 {
                let mean = weights.dot(&values) / weight;
                values.iter().zip(weights).map(|(v, weight)| weight * (v - mean).powi(2)).sum()
            };
            if ends.lines == 2 {
                let own = grown * range * (weight / spread(x)).sqrt();
                // Rounding is then as large as all that the rows say about a straight line.
                if own >= 1.0 {
                    at_one_place += 1.0;
                    apart += spread(response);
                    continue;
                }
                loose += own;
            }
            heaviest = heaviest.max(weight);
            roots += weight.sqrt();
            let mut curve = Triangle::zeros(size, width);
            for ((&x, &weight), &response) in x.iter().zip(weights).zip(response) {
                let root = weight.sqrt();
                let first = evaluate(&basis, x, root, &mut row);
                curve.push(first, &mut row, root * response);
            }
            seen.push(curve);
        }

        // `(f″)²` has degree `2(degree − 2)` on a span, which this rule
        // integrates exactly.
        let (nodes, node_weights) = gauss_legendre(degree - 1);
        let mut bending = Triangle::zeros(size, width);
        for span in 0..free - degree {
            let (left, right) = (knots[span + degree], knots[span + degree + 1]);
            let (center, half) = (0.5 * (left + right), 0.5 * (right - left));
            for (node, weight) in nodes.iter().zip(&node_weights) {
                let (at, root) = (center + half * node, (half * weight).sqrt());
                let first = evaluate(&curvature, at, root, &mut row);
                bending.push(first, &mut row, 0.0);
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
        Ok(Self {
            seen,
            observations: data.weights.iter().filter(|weight| **weight > 0.0).count() as f64,
            bounds: data.scale,
            at_one_place,
            apart,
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

    fn evidence(&self, rho: f64) -> Option<Evidence> {
        // No row then says anything of a bend.
        if self.seen.is_empty() {
            return None;
        }
        let (size, width) = (self.bending.rhs.len(), self.bending.width);
        let bent = size - self.lines;
        let root = (0.5 * rho).exp();
        let (mut misfit, mut log_det) = (self.apart, 0.0);
        let (mut penalized, mut roughness) = (0.0, 0.0);
        let mut row = vec![0.0; width];
        for seen in &self.seen {
            let mut stacked = Triangle::zeros(size, width);
            for column in 0..size {
                row.copy_from_slice(seen.row(column));
                stacked.push(column, &mut row, seen.rhs[column]);
                if column < bent {
                    let bend = self.bending.row(column);
                    row.iter_mut().zip(bend).for_each(|(entry, bend)| *entry = root * bend);
                    stacked.push(column, &mut row, 0.0);
                }
            }
            misfit += seen.misfit + stacked.misfit;
            log_det += stacked.log_det(size);
            penalized += rho.exp() * stacked.squares_through_inverse(&self.bending, bent);
            let beta = stacked.solve();
            for row in 0..bent {
                let bend = self.bending.row(row).iter().zip(&beta[row..]);
                roughness += bend.map(|(entry, beta)| entry * beta).sum::<f64>().powi(2);
            }
        }
        let curves = self.seen.len() as f64;
        let rows = self.bounds.counted(self.observations);
        let freedom = rows - curves * self.lines as f64 - self.at_one_place;
        let scale = self.bounds.hold(misfit / freedom);
        if !(scale > 0.0) {
            return None;
        }
        let misfit_term = freedom * scale.ln() + misfit / scale;
        let prior = curves * (self.normalizer - bent as f64 * rho);
        let value = 0.5 * (misfit_term + log_det + prior);
        if !value.is_finite() {
            return None;
        }
        Some(Evidence {
            rho,
            value,
            penalized,
            free: curves * size as f64 + self.at_one_place - penalized,
            roughness,
            scale,
            misfit,
        })
    }

    fn rounding(&self, rho: f64) -> f64 {
        (0.5 * (self.hidden - rho)).exp() + self.loose
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{BSplineBasisSpec, BSplineIdentifiability};
    use crate::smooth::{ByVariableSpec, FactorSmoothSpec};
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::{Array2, concatenate};

    const DEGREE: usize = 3;

    fn covariate(rows: usize) -> Array1<f64> {
        Array1::from_shape_fn(rows, |i| (i as f64 + 0.5) / rows as f64)
    }

    fn knots(x: &Array1<f64>, size: usize) -> Array1<f64> {
        automatic_knot_vector(x.view(), size, BSplineKnotPlacement::Uniform, DEGREE).expect("knots")
    }

    fn model(x: &Array1<f64>, data: &WorkingData<'_>, size: usize) -> SizeModel {
        let ends = Ends::new(Default::default());
        SizeModel::new(x, data, &[x.len()], &knots(x, size), DEGREE, &ends).expect("valid knots")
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
            let data = WorkingData { response: response.view(), weights: weights.view(), scale };
            for ends in all_ends() {
                let at_the_line = |size: usize| {
                    let model = SizeModel::new(&x, &data, &[400], &knots(&x, size), DEGREE, &ends);
                    let model = model.expect("valid knots");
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
        let data = WorkingData {
            response: response.view(),
            weights: weights.view(),
            scale: Scale::PROFILED,
        };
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

            let model = SizeModel::new(&x, &data, &[400], &knots, DEGREE, &ends);
            let found = model.expect("valid knots").evidence(rho).expect("a scale");
            let penalized = rho.exp() * (&inverse * &penalty).sum();
            for (name, found, defined) in [
                ("value", found.value, value),
                ("penalized", found.penalized, penalized),
                ("roughness", found.roughness, roughness),
                ("scale", found.scale, scale),
            ] {
                let near = (found - defined).abs() < 1e-8 * (1.0 + defined.abs());
                assert!(near, "ends {:?}, {name}: {found} against {defined}", ends.lost);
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
            let data = WorkingData { response: response.view(), weights: weights.view(), scale };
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
            let data = WorkingData { response, weights, scale };
            SizeModel::new(&x.slice(own).to_owned(), &data, curves, &knots, DEGREE, &ends)
                .expect("valid knots")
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
            ("roughness", together.roughness, sum(|one| one.roughness)),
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
            let data = WorkingData {
                response: response.view(),
                weights: weights.view(),
                scale: Scale::PROFILED,
            };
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
            let data = WorkingData {
                response: response.view(),
                weights: weights.view(),
                scale: Scale::known(1.0),
            };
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
            let data = WorkingData {
                response: response.view(),
                weights: weights.view(),
                scale: Scale::PROFILED,
            };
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
            let data = WorkingData {
                response: response.view(),
                weights: weights.view(),
                scale: Scale::known(1.0),
            };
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
        let data = WorkingData {
            response: response.view(),
            weights: weights.view(),
            scale: Scale::PROFILED,
        };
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
            let data = WorkingData {
                response: response.view(),
                weights: weights.view(),
                scale: Scale::PROFILED,
            };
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
            let data = WorkingData {
                response: response.view(),
                weights: weights.view(),
                scale: Scale::PROFILED,
            };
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
            let data = WorkingData {
                response: response.view(),
                weights: weights.view(),
                scale: Scale::PROFILED,
            };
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
