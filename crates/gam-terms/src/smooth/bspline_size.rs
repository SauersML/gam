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
    BSplineKnotSpec, BasisError, BasisEvalKind, BasisEvalScratch, OneDimensionalBoundary,
    automatic_knot_vector, evaluate_splines_sparsewith_kind, refined_internal_knots,
};
use gam_math::special::gauss_legendre;
use gam_problem::log_gradient_resolution;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, Axis, s};

/// The upper band of a matrix: `[[i, j]]` holds entry `(i, i + j)`.
type Band = Array2<f64>;

/// The working data of one smooth.
pub struct WorkingData<'a> {
    pub response: ArrayView1<'a, f64>,
    pub weights: ArrayView1<'a, f64>,
    /// The scale the weights leave out, or `None` where it is profiled.
    pub scale: Option<f64>,
}

/// The internal knots `basis` needs for `data`, at least those it has: the
/// smallest size of its nested chain, up to `limit`, from which every step up
/// to the size of best evidence moves the curve by at most `negligible` of its
/// posterior variance.
///
/// `None` for a basis this score does not cover: it needs one automatically
/// sized open B-spline of one column under `∫(f″)²`.
pub fn needed_internal_knots(
    basis: &SmoothBasisSpec,
    values: ArrayView2<'_, f64>,
    limit: usize,
    data: &WorkingData<'_>,
    negligible: f64,
) -> Result<Option<usize>, BasisError> {
    let SmoothBasisSpec::BSpline1D { feature_col, spec } = basis else {
        return Ok(None);
    };
    let BSplineKnotSpec::Automatic { num_internal_knots, placement, .. } = &spec.knotspec else {
        return Ok(None);
    };
    if spec.penalty_order != 2 || !matches!(spec.boundary, OneDimensionalBoundary::Open) {
        return Ok(None);
    }
    let x = values.column(*feature_col);
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let sorted = |column: ArrayView1<'_, f64>| column.select(Axis(0), &order);
    let (x, response, weights) = (sorted(x), sorted(data.response), sorted(data.weights));
    let data =
        WorkingData { response: response.view(), weights: weights.view(), scale: data.scale };
    let mut size = *num_internal_knots;
    let mut needed = size;
    let mut run_start = size;
    let mut best = f64::INFINITY;
    let mut previous: Option<Array1<f64>> = None;
    loop {
        let knots = automatic_knot_vector(x.view(), size, *placement, spec.degree)?;
        let model = SizeModel::new(&x, &data, &knots, spec.degree);
        let Some(point) = model.best_evidence() else {
            break;
        };
        let curve = model.curve(&point.beta);
        let step = previous.map_or(f64::INFINITY, |previous| {
            let moved = &curve - &previous;
            (&moved * &moved * data.weights).sum()
        });
        if step > negligible * point.scale * (point.beta.len() as f64 - point.penalized) {
            run_start = size;
        }
        if point.value < best {
            best = point.value;
            needed = run_start;
        }
        previous = Some(curve);
        size = refined_internal_knots(size);
        if size > limit {
            break;
        }
    }
    Ok(Some(needed))
}

/// Rows rotated one at a time into an upper triangle `R`, so that `RᵀR` is the
/// sum of their squares. That sum itself is never formed: `G + λS` loses `G` to
/// rounding long before `λ` turns the curve into its straight line.
struct Triangle {
    band: Band,
    /// The rotated responses.
    rhs: Array1<f64>,
    /// The squared part of the responses that no coefficient reaches.
    misfit: f64,
    row: Vec<f64>,
}

impl Triangle {
    fn zeros(size: usize, width: usize) -> Self {
        Self {
            band: Band::zeros((size, width)),
            rhs: Array1::zeros(size),
            misfit: 0.0,
            row: vec![0.0; width],
        }
    }

    /// Add a row whose nonzero stretch starts at column `first`. Rows come in
    /// the order of `first`, so the triangle holds nothing right of this
    /// stretch and `width` rotations use the row up.
    fn push(&mut self, first: usize, stretch: impl Iterator<Item = f64>, mut response: f64) {
        for (entry, value) in self.row.iter_mut().zip(stretch) {
            *entry = value;
        }
        for column in first..(first + self.row.len()).min(self.rhs.len()) {
            let mut kept = self.band.row_mut(column);
            let lead = self.row[0];
            if lead != 0.0 {
                let length = kept[0].hypot(lead);
                let (cos, sin) = (kept[0] / length, lead / length);
                let rotate = |kept: &mut f64, entry: &mut f64| {
                    (*kept, *entry) = (cos * *kept + sin * *entry, cos * *entry - sin * *kept);
                };
                kept.iter_mut().zip(&mut self.row).for_each(|(kept, entry)| rotate(kept, entry));
                rotate(&mut self.rhs[column], &mut response);
            }
            self.row[0] = 0.0;
            self.row.rotate_left(1);
        }
        self.misfit += response * response;
    }

    /// `ln` of the determinant of the leading `size` rows and columns of `RᵀR`.
    fn log_det(&self, size: usize) -> f64 {
        2.0 * self.band.slice(s![..size, 0]).mapv(f64::ln).sum()
    }

    /// `RᵀR`.
    fn gram(&self) -> Band {
        let (size, width) = self.band.dim();
        let mut gram = Band::zeros((size, width));
        for (row, entries) in self.band.outer_iter().enumerate() {
            for a in 0..width.min(size - row) {
                for b in a..width {
                    gram[[row + a, b - a]] += entries[a] * entries[b];
                }
            }
        }
        gram
    }

    /// `R⁻¹` times the rotated responses.
    fn solve(&self) -> Array1<f64> {
        let (size, width) = self.band.dim();
        let mut x = self.rhs.clone();
        for i in (0..size).rev() {
            let known: f64 = (1..width.min(size - i)).map(|j| self.band[[i, j]] * x[i + j]).sum();
            x[i] = (x[i] - known) / self.band[[i, 0]];
        }
        x
    }

    /// The band of `(RᵀR)⁻¹`, by Takahashi's recurrence from the last row.
    fn selected_inverse(&self) -> Band {
        let (size, width) = self.band.dim();
        let mut inverse = Band::zeros((size, width));
        for row in (0..size).rev() {
            let right = width.min(size - row);
            for j in (0..right).rev() {
                let known: f64 = (1..right)
                    .map(|k| self.band[[row, k]] * inverse[[row + j.min(k), j.abs_diff(k)]])
                    .sum();
                let diagonal = if j == 0 { self.band[[row, 0]].recip() } else { 0.0 };
                inverse[[row, j]] = (diagonal - known) / self.band[[row, 0]];
            }
        }
        inverse
    }
}

/// One size of a chain against the working data.
struct SizeModel {
    /// The first column of each row's nonzero stretch, and the stretches.
    first: Vec<usize>,
    stretches: Array2<f64>,
    /// The weighted rows with their responses, and `G = BᵀWB`.
    seen: Triangle,
    gram: Band,
    /// `[[c, .., ..]]`: rows over the columns from `c` whose squares sum to the
    /// penalty of span `c`.
    bending: Array3<f64>,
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
    beta: Array1<f64>,
}

impl SizeModel {
    /// `x` ascends.
    fn new(
        x: &Array1<f64>,
        data: &WorkingData<'_>,
        knots: &Array1<f64>,
        degree: usize,
    ) -> Self {
        let (size, width) = (knots.len() - degree - 1, degree + 1);
        let mut scratch = BasisEvalScratch::new(degree);
        let mut evaluate = |at: f64, kind: BasisEvalKind, values: &mut [f64]| {
            evaluate_splines_sparsewith_kind(at, degree, knots.view(), kind, values, &mut scratch)
        };
        let mut values = vec![0.0; width];

        let mut first = Vec::with_capacity(x.len());
        let mut stretches = Array2::zeros((x.len(), width));
        let mut seen = Triangle::zeros(size, width);
        for (row, mut stretch) in stretches.outer_iter_mut().enumerate() {
            let column = evaluate(x[row], BasisEvalKind::Basis, &mut values);
            let root = data.weights[row].sqrt();
            seen.push(column, values.iter().map(|value| root * value), root * data.response[row]);
            stretch.assign(&ArrayView1::from(&values));
            first.push(column);
        }

        // `(f″)²` has degree `2(degree − 2)` on a span, which this rule
        // integrates exactly.
        let (nodes, node_weights) = gauss_legendre(degree - 1);
        let mut bending = Array3::zeros((size - degree, nodes.len(), width));
        let mut penalty = Triangle::zeros(size, width);
        for (span, mut rows) in bending.outer_iter_mut().enumerate() {
            let (left, right) = (knots[span + degree], knots[span + degree + 1]);
            let (center, half) = (0.5 * (left + right), 0.5 * (right - left));
            for (at, mut row) in rows.outer_iter_mut().enumerate() {
                evaluate(center + half * nodes[at], BasisEvalKind::SecondDerivative, &mut values);
                row.assign(&ArrayView1::from(&values));
                row *= (half * node_weights[at]).sqrt();
                penalty.push(span, row.iter().copied(), 0.0);
            }
        }

        let gram = seen.gram();
        let seen_at_all = gram.column(0).into_iter().filter(|&&seen| seen > 0.0);
        let least_seen = seen_at_all.fold(f64::INFINITY, |least, &seen| least.min(seen));
        let stiffest = penalty.gram().column(0).fold(0.0_f64, |most, &stiff| most.max(stiff));
        // A curve without its chord obeys `f(x)² ≤ (L³/48)∫(f″)²` on a range of
        // length `L`, so no direction outweighs its penalty beyond the upper edge.
        let range = knots[size] - knots[degree];
        let last_step = (knots[size + degree - 1] - knots[size - 1]) / degree as f64;
        Self {
            first,
            stretches,
            seen,
            gram,
            bending,
            observations: data.weights.iter().filter(|weight| **weight > 0.0).count() as f64,
            fixed_scale: data.scale,
            domain: (
                (least_seen / stiffest).ln() + log_gradient_resolution(),
                (data.weights.sum() * range.powi(3) / 48.0).ln() - log_gradient_resolution(),
            ),
            normalizer: 2.0 * last_step.ln() - penalty.log_det(size - 2),
        }
    }

    fn curve(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.first
            .iter()
            .zip(self.stretches.outer_iter())
            .map(|(&first, stretch)| stretch.dot(&beta.slice(s![first..first + stretch.len()])))
            .collect()
    }

    /// `None` where the working response leaves no scale to profile, or the rows
    /// do not determine a straight line.
    fn evidence(&self, rho: f64) -> Option<Evidence> {
        let (size, width) = self.gram.dim();
        let penalty_rank = size as f64 - 2.0;
        let root = (0.5 * rho).exp();
        let mut stacked = Triangle::zeros(size, width);
        for column in 0..size {
            let seen = self.seen.band.row(column);
            stacked.push(column, seen.iter().copied(), self.seen.rhs[column]);
            if column < self.bending.len_of(Axis(0)) {
                for bend in self.bending.index_axis(Axis(0), column).outer_iter() {
                    stacked.push(column, bend.iter().map(|value| root * value), 0.0);
                }
            }
        }
        let beta = stacked.solve();
        let inverse = stacked.selected_inverse();
        let unpenalized = 2.0 * (&inverse * &self.gram).sum()
            - inverse.column(0).dot(&self.gram.column(0));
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
            roughness: self
                .bending
                .outer_iter()
                .enumerate()
                .map(|(span, rows)| {
                    let bend = rows.dot(&beta.slice(s![span..span + width]));
                    bend.dot(&bend)
                })
                .sum(),
            scale,
            beta,
        })
    }

    /// The global optimum over `ρ`, to within the resolution `1/2n` of a
    /// criterion of `n` rows. The monotone parts of the slope
    /// `½[λβ̂ᵀSβ̂/φ + tr((G + λS)⁻¹λS) − rank S]` bound it on a cell from the
    /// cell's two ends, so a cell is dropped once it provably holds nothing
    /// better and halved otherwise.
    fn best_evidence(&self) -> Option<Evidence> {
        let penalty_rank = self.gram.nrows() as f64 - 2.0;
        let resolution = 0.5 / self.observations;
        let slope = |lambda_at: &Evidence, curve_at: &Evidence, trace_at: &Evidence| {
            0.5 * (lambda_at.rho.exp() * curve_at.roughness / curve_at.scale + trace_at.penalized
                - penalty_rank)
        };
        let mut points = vec![self.evidence(self.domain.0)?, self.evidence(self.domain.1)?];
        let mut best = if points[1].value < points[0].value { 1 } else { 0 };
        let mut cells = vec![(0, 1)];
        while let Some((left, right)) = cells.pop() {
            let (a, b) = (&points[left], &points[right]);
            let width = b.rho - a.rho;
            let floor = (a.value + width * slope(a, b, a).min(0.0))
                .max(b.value - width * slope(b, a, b).max(0.0));
            if floor >= points[best].value - resolution {
                continue;
            }
            let middle = self.evidence(0.5 * (a.rho + b.rho))?;
            points.push(middle);
            let middle = points.len() - 1;
            if points[middle].value < points[best].value {
                best = middle;
            }
            cells.extend([(left, middle), (middle, right)]);
        }
        Some(points.swap_remove(best))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{BSplineBasisSpec, BSplineIdentifiability, BSplineKnotPlacement};
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;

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
        let (size, rho) = (model.gram.nrows(), -3.0_f64);
        let mut design = Array2::<f64>::zeros((x.len(), size));
        for (row, &first) in model.first.iter().enumerate() {
            design.slice_mut(s![row, first..=first + DEGREE]).assign(&model.stretches.row(row));
        }
        let mut penalty = Array2::<f64>::zeros((size, size));
        for (span, rows) in model.bending.outer_iter().enumerate() {
            let columns = span..=span + DEGREE;
            let mut block = penalty.slice_mut(s![columns.clone(), columns]);
            block += &rows.t().dot(&rows);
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
            knots.slice(s![i + 1..=i + DEGREE]).sum() / DEGREE as f64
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
            ("curve", (model.curve(&found.beta) - design.dot(&beta)).mapv(f64::abs).sum(), 0.0),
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
            let found = model.best_evidence().expect("a scale").value;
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
            let needed =
                needed_internal_knots(&basis, values, 700, &data, 0.02).expect("a valid basis");
            assert!(needed.is_some_and(|needed| needed >= 400), "range {range}: {needed:?}");
        }
    }
}
