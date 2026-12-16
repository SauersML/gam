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

use super::SmoothBasisSpec;
use crate::basis::{
    BSplineKnotSpec, BasisError, OneDimensionalBoundary, automatic_knot_vector,
    refined_internal_knots,
};
use gam_math::special::gauss_legendre;
use gam_problem::log_gradient_resolution;
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

/// The working data of one smooth.
pub struct WorkingData<'a> {
    pub response: ArrayView1<'a, f64>,
    pub weights: ArrayView1<'a, f64>,
    /// The scale the weights leave out, or `None` where it is profiled.
    pub scale: Option<f64>,
}

/// The internal knots `basis` needs for `data`, at least those it has: the
/// smallest size of its nested chain, up to `limit`, whose evidence no other
/// size betters by more than its criterion resolves.
///
/// `None` for a basis this score does not cover: it needs one automatically
/// sized open B-spline of one column with free ends under `∫(f″)²`. It knows
/// nothing of a shape constraint; the refit at the size decides.
pub fn needed_internal_knots(
    basis: &SmoothBasisSpec,
    values: ArrayView2<'_, f64>,
    limit: usize,
    data: &WorkingData<'_>,
) -> Result<Option<usize>, BasisError> {
    let SmoothBasisSpec::BSpline1D { feature_col, spec } = basis else {
        return Ok(None);
    };
    let BSplineKnotSpec::Automatic { num_internal_knots, placement, .. } = &spec.knotspec else {
        return Ok(None);
    };
    let open = matches!(spec.boundary, OneDimensionalBoundary::Open)
        && spec.boundary_conditions.is_free();
    if spec.penalty_order != 2 || spec.degree < 2 || !open {
        return Ok(None);
    }
    let x = values.column(*feature_col);
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let sorted = |column: ArrayView1<'_, f64>| column.select(Axis(0), &order);
    let (x, response, weights) = (sorted(x), sorted(data.response), sorted(data.weights));
    let data =
        WorkingData { response: response.view(), weights: weights.view(), scale: data.scale };
    let next = |&size: &usize| Some(refined_internal_knots(size)).filter(|&next| next <= limit);
    let sizes: Vec<usize> = std::iter::successors(Some(*num_internal_knots), next).collect();
    let optima = sizes
        .par_iter()
        .map(|&size| {
            let knots = automatic_knot_vector(x.view(), size, *placement, spec.degree)?;
            let model = SizeModel::new(&x, &data, &knots, spec.degree);
            Ok(model.best_evidence().map(|value| (value, model.resolution())))
        })
        .collect::<Result<Vec<_>, BasisError>>()?;
    // The first size without a finite evidence ends the chain.
    let scored = || optima.iter().map_while(|&optimum| optimum);
    let bar = scored().map(|(value, resolution)| value + resolution).fold(f64::INFINITY, f64::min);
    let needed = scored().position(|(value, _)| value <= bar).map_or(sizes[0], |at| sizes[at]);
    Ok(Some(needed))
}

/// The `order`-th derivatives of the B-splines on ascending `knots`, at points
/// between the first and the last knot.
struct SplineRows<'a> {
    knots: &'a [f64],
    degree: usize,
    order: usize,
}

impl SplineRows<'_> {
    fn ncols(&self) -> usize {
        self.knots.len() - self.degree - 1
    }

    /// Write the `degree + 1` splines that are nonzero around `x` into `row` and
    /// return the first one's column. Cox and de Boor's recurrence raises the
    /// degree, and its last `order` steps differentiate as well:
    /// `B'_{i,d} = d·(B_{i,d−1}/(t_{i+d} − t_i) − B_{i+1,d−1}/(t_{i+d+1} − t_{i+1}))`.
    /// Every divisor is the width of an interval that holds the span of `x`.
    fn row(&self, x: f64, row: &mut [f64]) -> usize {
        let Self { knots, degree, order } = *self;
        let inner = &knots[degree + 1..self.ncols()];
        // The last knot belongs to the span on its left.
        let first = inner.partition_point(|&knot| knot <= x && knot < knots[knots.len() - 1]);
        let span = first + degree;
        row[0] = 1.0;
        for d in 1..=degree {
            let mut carried = 0.0;
            for r in 0..d {
                let (left, right) = (knots[span + 1 + r - d], knots[span + r + 1]);
                let share = row[r] / (right - left);
                if d <= degree - order {
                    row[r] = carried + (right - x) * share;
                    carried = (x - left) * share;
                } else {
                    row[r] = carried - d as f64 * share;
                    carried = d as f64 * share;
                }
            }
            row[d] = carried;
        }
        first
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

    /// The upper band of `RᵀR`, stored like `R`.
    fn gram(&self) -> Vec<f64> {
        let (size, width) = (self.rhs.len(), self.width);
        let mut gram = vec![0.0; self.band.len()];
        for (row, entries) in self.band.chunks_exact(width).enumerate() {
            for a in 0..width.min(size - row) {
                for b in a..width {
                    gram[(row + a) * width + b - a] += entries[a] * entries[b];
                }
            }
        }
        gram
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

    /// `tr((RᵀR)⁻¹G)` for the upper band of `G`. Takahashi's recurrence gives
    /// the band of the inverse from the last row up.
    fn trace_of_inverse_times(&self, gram: &[f64]) -> f64 {
        let (size, width) = (self.rhs.len(), self.width);
        let mut inverse = vec![0.0; self.band.len()];
        let mut trace = 0.0;
        for row in (0..size).rev() {
            let entries = self.row(row);
            let right = width.min(size - row);
            for j in (0..right).rev() {
                let known: f64 = (1..right)
                    .map(|k| entries[k] * inverse[(row + j.min(k)) * width + j.abs_diff(k)])
                    .sum();
                let diagonal = if j == 0 { entries[0].recip() } else { 0.0 };
                let entry = (diagonal - known) / entries[0];
                inverse[row * width + j] = entry;
                let both_halves = if j == 0 { 1.0 } else { 2.0 };
                trace += both_halves * entry * gram[row * width + j];
            }
        }
        trace
    }
}

/// One size of a chain against the working data.
struct SizeModel {
    /// The weighted rows with their responses, and `G = BᵀWB`.
    seen: Triangle,
    gram: Vec<f64>,
    /// A root of the penalty. Its last two rows are zero but for rounding, the
    /// straight lines being free, and are left out.
    bending: Triangle,
    observations: f64,
    fixed_scale: Option<f64>,
    /// The range of `ρ` outside which the penalty is nothing or everything.
    domain: (f64, f64),
    /// `2 ln(ξ_k − ξ_{k−1}) − ln|S₋|`, with `S₋` the penalty without its last
    /// two coefficients and `ξ` the Greville abscissae. By the principal-minor
    /// identity of a singular matrix this is `ln|ZᵀZ| − ln|S|₊` for the
    /// coefficients `Z` of the functions `1` and `x`: a flat prior on the line
    /// itself, whatever basis carries it, which makes sizes comparable.
    normalizer: f64,
}

/// The evidence of one size at one `ρ = ln λ`, with the quantities whose
/// monotonicity in `ρ` bounds its slope between two points.
struct Evidence {
    rho: f64,
    /// The negative log restricted likelihood, up to a constant all sizes
    /// share.
    value: f64,
    /// `tr((G + λS)⁻¹λS)`, increasing in `ρ`.
    penalized: f64,
    /// `β̂ᵀSβ̂`, decreasing in `ρ`.
    roughness: f64,
    /// `φ`: fixed, or profiled and then increasing in `ρ`.
    scale: f64,
}

impl SizeModel {
    /// `x` ascends.
    fn new(
        x: &Array1<f64>,
        data: &WorkingData<'_>,
        knots: &Array1<f64>,
        degree: usize,
    ) -> Self {
        let knots = &knots.to_vec();
        let basis = SplineRows { knots, degree, order: 0 };
        let curvature = SplineRows { knots, degree, order: 2 };
        let (size, width) = (basis.ncols(), degree + 1);
        let evaluate = |rows: &SplineRows<'_>, at: f64, scale: f64, row: &mut [f64]| {
            let first = rows.row(at, row);
            row.iter_mut().for_each(|value| *value *= scale);
            first
        };
        let mut row = vec![0.0; width];

        let mut seen = Triangle::zeros(size, width);
        for ((&x, &weight), &response) in x.iter().zip(data.weights).zip(data.response) {
            let root = weight.sqrt();
            let first = evaluate(&basis, x, root, &mut row);
            seen.push(first, &mut row, root * response);
        }

        // `(f″)²` has degree `2(degree − 2)` on a span, which this rule
        // integrates exactly.
        let (nodes, node_weights) = gauss_legendre(degree - 1);
        let mut bending = Triangle::zeros(size, width);
        for span in 0..size - degree {
            let (left, right) = (knots[span + degree], knots[span + degree + 1]);
            let (center, half) = (0.5 * (left + right), 0.5 * (right - left));
            for (node, weight) in nodes.iter().zip(&node_weights) {
                evaluate(&curvature, center + half * node, (half * weight).sqrt(), &mut row);
                bending.push(span, &mut row, 0.0);
            }
        }

        let gram = seen.gram();
        let diagonal = |band: &[f64]| band.iter().copied().step_by(width).collect::<Vec<f64>>();
        let seen_at_all = diagonal(&gram).into_iter().filter(|&seen| seen > 0.0);
        let least_seen = seen_at_all.fold(f64::INFINITY, f64::min);
        let stiffest = diagonal(&bending.gram()).into_iter().fold(0.0, f64::max);
        // A curve without its chord obeys `f(x)² ≤ (L³/48)∫(f″)²` on a range of
        // length `L`, so no direction outweighs its penalty beyond the upper edge.
        let range = knots[size] - knots[degree];
        let last_step = (knots[size + degree - 1] - knots[size - 1]) / degree as f64;
        Self {
            seen,
            gram,
            observations: data.weights.iter().filter(|weight| **weight > 0.0).count() as f64,
            fixed_scale: data.scale,
            domain: (
                (least_seen / stiffest).ln() + log_gradient_resolution(),
                (data.weights.sum() * range.powi(3) / 48.0).ln() - log_gradient_resolution(),
            ),
            normalizer: 2.0 * last_step.ln() - bending.log_det(size - 2),
            bending,
        }
    }

    /// `None` where the working response leaves no scale to profile, or the rows
    /// do not determine a straight line.
    fn evidence(&self, rho: f64) -> Option<Evidence> {
        let (size, width) = (self.seen.rhs.len(), self.seen.width);
        let penalty_rank = size as f64 - 2.0;
        let root = (0.5 * rho).exp();
        let mut stacked = Triangle::zeros(size, width);
        let mut row = vec![0.0; width];
        for column in 0..size {
            row.copy_from_slice(self.seen.row(column));
            stacked.push(column, &mut row, self.seen.rhs[column]);
            if column < size - 2 {
                let bend = self.bending.row(column);
                row.iter_mut().zip(bend).for_each(|(entry, bend)| *entry = root * bend);
                stacked.push(column, &mut row, 0.0);
            }
        }
        let beta = stacked.solve();
        let unpenalized = stacked.trace_of_inverse_times(&self.gram);
        let misfit = self.seen.misfit + stacked.misfit;
        let freedom = self.observations - 2.0;
        let scale = self.fixed_scale.unwrap_or(misfit / freedom);
        if !(scale > 0.0) {
            return None;
        }
        let misfit_term = match self.fixed_scale {
            Some(scale) => misfit / scale,
            None => freedom * (scale.ln() + 1.0),
        };
        let log_det = stacked.log_det(size);
        let value = 0.5 * (misfit_term + log_det - penalty_rank * rho + self.normalizer);
        if !value.is_finite() {
            return None;
        }
        Some(Evidence {
            rho,
            value,
            penalized: size as f64 - unpenalized,
            roughness: (0..size - 2)
                .map(|row| {
                    let bend = self.bending.row(row).iter().zip(&beta[row..]);
                    bend.map(|(entry, beta)| entry * beta).sum::<f64>().powi(2)
                })
                .sum(),
            scale,
        })
    }

    /// What a criterion of `n` rows resolves, `1/2n`.
    fn resolution(&self) -> f64 {
        0.5 / self.observations
    }

    /// The least value over `ρ`, to within the resolution. The monotone parts of
    /// the slope `½[λβ̂ᵀSβ̂/φ + tr((G + λS)⁻¹λS) − rank S]` bound it on a cell from
    /// the cell's two ends, so a cell is dropped once it provably holds nothing
    /// better and halved otherwise.
    fn best_evidence(&self) -> Option<f64> {
        let penalty_rank = self.seen.rhs.len() as f64 - 2.0;
        let slope = |lambda_at: &Evidence, curve_at: &Evidence, trace_at: &Evidence| {
            0.5 * (lambda_at.rho.exp() * curve_at.roughness / curve_at.scale + trace_at.penalized
                - penalty_rank)
        };
        let mut points = vec![self.evidence(self.domain.0)?, self.evidence(self.domain.1)?];
        let mut best = if points[1].value < points[0].value { 1 } else { 0 };
        let mut cells = vec![(0, 1)];
        while !cells.is_empty() {
            let bar = points[best].value - self.resolution();
            cells.retain(|&(left, right)| {
                let (a, b) = (&points[left], &points[right]);
                let width = b.rho - a.rho;
                let floor = (a.value + width * slope(a, b, a).min(0.0))
                    .max(b.value - width * slope(b, a, b).max(0.0));
                floor < bar
            });
            let middle = |&(left, right): &(usize, usize)| {
                self.evidence(0.5 * (points[left].rho + points[right].rho))
            };
            let middles = cells.par_iter().map(middle).collect::<Option<Vec<Evidence>>>()?;
            let mut halves = Vec::with_capacity(2 * cells.len());
            for ((left, right), middle) in cells.into_iter().zip(middles) {
                let at = points.len();
                if middle.value < points[best].value {
                    best = at;
                }
                points.push(middle);
                halves.extend([(left, at), (at, right)]);
            }
            cells = halves;
        }
        Some(points[best].value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{BSplineBasisSpec, BSplineIdentifiability, BSplineKnotPlacement};
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::{Array2, s};

    const DEGREE: usize = 3;

    fn covariate(rows: usize) -> Array1<f64> {
        Array1::from_shape_fn(rows, |i| (i as f64 + 0.5) / rows as f64)
    }

    fn knots(x: &Array1<f64>, size: usize) -> Array1<f64> {
        automatic_knot_vector(x.view(), size, BSplineKnotPlacement::Uniform, DEGREE).expect("knots")
    }

    fn model(x: &Array1<f64>, data: &WorkingData<'_>, size: usize) -> SizeModel {
        SizeModel::new(x, data, &knots(x, size), DEGREE)
    }

    /// With all weight on the penalty every size fits the same straight line
    /// under the same prior, so their evidence is one number.
    #[test]
    fn the_straight_line_has_one_evidence_at_every_size() {
        let x = covariate(400);
        let response = x.mapv(|x| 1.0 + 2.0 * x + (40.0 * x).sin());
        let weights = x.mapv(|x| 1.0 + x);
        for scale in [None, Some(1.0)] {
            let data = WorkingData { response: response.view(), weights: weights.view(), scale };
            let at_the_line = |size: usize| {
                let model = model(&x, &data, size);
                model.evidence(model.domain.1).expect("a scale").value
            };
            let first = at_the_line(8);
            for size in [17, 35, 71, 143, 287] {
                let value = at_the_line(size);
                assert!((value - first).abs() < 1e-5, "{size} knots: {value} against {first}");
            }
        }
    }

    /// The rotations and recurrences against dense matrices and the definition
    /// of the evidence.
    #[test]
    fn the_evidence_is_its_definition() {
        let x = covariate(400);
        let response = x.mapv(|x| (9.0 * x).sin() + 0.1 * (7919.0 * x).cos());
        let weights = x.mapv(|x| 1.0 + x);
        let data = WorkingData { response: response.view(), weights: weights.view(), scale: None };
        let (knots, model) = (knots(&x, 8), model(&x, &data, 8));
        let (size, rho) = (model.seen.rhs.len(), -3.0_f64);
        let knots = knots.to_vec();
        let dense = |order: usize, points: &[f64]| {
            let rows = SplineRows { knots: &knots, degree: DEGREE, order };
            let mut dense = Array2::<f64>::zeros((points.len(), size));
            for (mut out, &x) in dense.rows_mut().into_iter().zip(points) {
                let mut row = [0.0; DEGREE + 1];
                let first = rows.row(x, &mut row);
                out.slice_mut(s![first..=first + DEGREE]).assign(&ndarray::aview1(&row));
            }
            dense
        };
        let design = dense(0, &x.to_vec());
        let mut penalty = Array2::<f64>::zeros((size, size));
        let (nodes, node_weights) = gauss_legendre(4);
        for span in DEGREE..size {
            let half = 0.5 * (knots[span + 1] - knots[span]);
            for (node, weight) in nodes.iter().zip(&node_weights) {
                let bend = dense(2, &[knots[span] + half * (1.0 + node)]);
                penalty += &(bend.t().dot(&bend) * (half * weight));
            }
        }
        let weighted = &design * &weights.view().insert_axis(Axis(1));
        let system = weighted.t().dot(&design) + &(&penalty * rho.exp());
        let (spectrum, vectors) = system.eigh(Side::Lower).expect("a finite system");
        let inverse = (&vectors / &spectrum).dot(&vectors.t());
        let beta = inverse.dot(&weighted.t().dot(&response));
        let residual = &response - &design.dot(&beta);
        let roughness = beta.dot(&penalty.dot(&beta));
        let freedom = x.len() as f64 - 2.0;
        let misfit = (&residual * &residual * &weights).sum() + rho.exp() * roughness;
        let scale = misfit / freedom;
        let greville = Array1::from_shape_fn(size, |i| {
            knots[i + 1..=i + DEGREE].iter().sum::<f64>() / DEGREE as f64
        });
        let line = size as f64 * greville.dot(&greville) - greville.sum().powi(2);
        let stiffness = penalty.eigh(Side::Lower).expect("a finite penalty").0;
        let value = 0.5
            * (freedom * (scale.ln() + 1.0) + spectrum.mapv(f64::ln).sum()
                - (size as f64 - 2.0) * rho
                - stiffness.slice(s![2..]).mapv(f64::ln).sum()
                + line.ln());

        let found = model.evidence(rho).expect("a scale");
        let penalized = rho.exp() * (&inverse * &penalty).sum();
        for (name, found, defined) in [
            ("value", found.value, value),
            ("penalized", found.penalized, penalized),
            ("roughness", found.roughness, roughness),
            ("scale", found.scale, scale),
        ] {
            let near = 1e-8 * (1.0 + defined.abs());
            assert!((found - defined).abs() < near, "{name}: {found} against {defined}");
        }
    }

    /// The search meets the lowest value a fine scan of `ρ` finds.
    #[test]
    fn the_search_finds_the_global_optimum() {
        let x = covariate(400);
        let weights = Array1::ones(x.len());
        for frequency in [0.0, 3.0, 60.0] {
            let response = x.mapv(|x| (frequency * x).sin() + 0.3 * (7919.0 * x).cos());
            let data = WorkingData { response: response.view(), weights: weights.view(), scale: None };
            let model = model(&x, &data, 35);
            let (low, high) = model.domain;
            let scanned = (0..=4000)
                .filter_map(|i| model.evidence(low + (high - low) * f64::from(i) / 4000.0))
                .fold(f64::INFINITY, |least, point| least.min(point.value));
            let found = model.best_evidence().expect("a scale");
            assert!(found <= scanned + 0.5 / 400.0, "frequency {frequency}: {found} above {scanned}");
        }
    }

    /// 200 cycles over the range in noise of a third of their power: no size below
    /// two knots per cycle shows a gain, and the line's evidence there has to stay
    /// exact for the search to get past them. The second time one far row
    /// stretches the range, and most functions of every size see nothing.
    #[test]
    fn a_tone_far_beyond_the_first_size_is_found() {
        let basis = SmoothBasisSpec::BSpline1D {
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
        };
        let noise = |i: usize| (0.618_033_988_749_895 * (i * i) as f64).fract();
        for range in [1.0, 10.0] {
            let mut x = covariate(6000);
            x[5999] = range;
            let response = Array1::from_shape_fn(x.len(), |i| {
                let turn = std::f64::consts::TAU;
                (turn * 200.0 * x[i] / range).sin() + 0.85 * (turn * noise(i)).sin()
            });
            let weights = Array1::ones(x.len());
            let data =
                WorkingData { response: response.view(), weights: weights.view(), scale: None };
            let values = x.view().insert_axis(Axis(1));
            let needed = needed_internal_knots(&basis, values, 700, &data).expect("a valid basis");
            assert!(needed.is_some_and(|needed| needed >= 400), "range {range}: {needed:?}");
        }
    }
}
