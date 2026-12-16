//! The size a one-dimensional B-spline smooth needs, read from the working
//! model of a converged fit.
//!
//! Around a converged fit a smooth `f` sees Gaussian data: its partial working
//! response `z = f̂ + (y* − η̂)` with the working weights `W`. The penalty
//! `λ∫(f″)²` is a functional of the curve, so every size of the term's nested
//! chain poses the same prior to those data, and a size's restricted
//! likelihood says how much of the signal its span can carry. The normal
//! equations are banded, so one size costs `O(n)` and every size the data
//! identify is scored, not only the next one: a tone no small span resolves
//! shows no gain at all until the span that resolves it.

use super::SmoothBasisSpec;
use crate::basis::{
    BSplineKnotSpec, BasisError, BasisEvalKind, OneDimensionalBoundary, BasisEvalScratch, automatic_knot_vector,
    evaluate_splines_sparsewith_kind, refined_internal_knots,
};
use gam_math::special::gauss_legendre;
use gam_problem::log_gradient_resolution;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};

/// The lower band of a symmetric matrix: `[[i, j]]` holds entry `(i, i − j)`.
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
    let mut size = *num_internal_knots;
    let mut needed = size;
    let mut run_start = size;
    let mut best = f64::INFINITY;
    let mut previous: Option<Array1<f64>> = None;
    loop {
        let knots = automatic_knot_vector(x, size, *placement, spec.degree)?;
        let equations = NormalEquations::new(x, data, &knots, spec.degree);
        // A function no row sees, or a factor that breaks down with next to no
        // penalty, ends the sizes these rows identify.
        let Some((equations, point)) = equations
            .and_then(|equations| equations.best_evidence().map(|point| (equations, point)))
        else {
            break;
        };
        let curve = equations.curve(&point.beta);
        let step = previous.map_or(f64::INFINITY, |previous| {
            let moved = &curve - &previous;
            (&moved * &moved * data.weights).sum()
        });
        if step > negligible * point.scale * (equations.rhs.len() as f64 - point.penalized) {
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

/// One size of a chain and its normal equations against the working data.
struct NormalEquations {
    /// The first column and the values of each row's nonzero stretch.
    rows: Vec<(usize, Vec<f64>)>,
    gram: Band,
    penalty: Band,
    rhs: Array1<f64>,
    response_energy: f64,
    observations: f64,
    fixed_scale: Option<f64>,
    /// The range of `ρ` outside which the penalty is nothing or everything.
    domain: (f64, f64),
    /// `2 ln(ξ₂ − ξ₁) − ln|S₋|`, with `S₋` the penalty without its first two
    /// coefficients and `ξ` the Greville abscissae. By the principal-minor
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

impl NormalEquations {
    /// `None` when a function of the basis has no weight in the data.
    fn new(
        x: ArrayView1<'_, f64>,
        data: &WorkingData<'_>,
        knots: &Array1<f64>,
        degree: usize,
    ) -> Option<Self> {
        let size = knots.len() - degree - 1;
        let mut scratch = BasisEvalScratch::new(degree);
        let mut stretch = |at: f64, kind: BasisEvalKind| {
            let mut values = vec![0.0; degree + 1];
            let first = evaluate_splines_sparsewith_kind(
                at,
                degree,
                knots.view(),
                kind,
                &mut values,
                &mut scratch,
            );
            (first, values)
        };
        let accumulate = |band: &mut Band, (first, values): &(usize, Vec<f64>), weight: f64| {
            for (a, &left) in values.iter().enumerate() {
                for (b, &right) in values[..=a].iter().enumerate() {
                    band[[first + a, a - b]] += weight * left * right;
                }
            }
        };

        let mut gram = Band::zeros((size, degree + 1));
        let mut rhs = Array1::zeros(size);
        let rows: Vec<_> = x.iter().map(|&at| stretch(at, BasisEvalKind::Basis)).collect();
        for ((row, &weight), &response) in rows.iter().zip(data.weights).zip(data.response) {
            accumulate(&mut gram, row, weight);
            for (offset, value) in row.1.iter().enumerate() {
                rhs[row.0 + offset] += weight * value * response;
            }
        }
        // `(f″)²` has degree `2(degree − 2)` on a span, which this rule
        // integrates exactly.
        let (nodes, node_weights) = gauss_legendre(degree - 1);
        let mut penalty = Band::zeros((size, degree + 1));
        for span in degree..size {
            let (center, half) = (
                0.5 * (knots[span + 1] + knots[span]),
                0.5 * (knots[span + 1] - knots[span]),
            );
            for (node, weight) in nodes.iter().zip(&node_weights) {
                let row = stretch(center + half * node, BasisEvalKind::SecondDerivative);
                accumulate(&mut penalty, &row, half * weight);
            }
        }

        let least_seen = gram.column(0).fold(f64::INFINITY, |least, &seen| least.min(seen));
        let stiffest = penalty.column(0).fold(0.0_f64, |most, &stiff| most.max(stiff));
        let mut pinned = penalty.slice(s![2.., ..]).to_owned();
        let log_det = factor(&mut pinned).filter(|_| least_seen > 0.0)?;
        // A curve without its chord obeys `f(x)² ≤ (L³/48)∫(f″)²` on a range of
        // length `L`, so no direction outweighs its penalty beyond the upper edge.
        let range = knots[size] - knots[degree];
        let total_weight: f64 = data.weights.sum();
        Some(Self {
            rows,
            gram,
            penalty,
            rhs,
            response_energy: (&data.response * &data.response * data.weights).sum(),
            observations: data.weights.iter().filter(|weight| **weight > 0.0).count() as f64,
            fixed_scale: data.scale,
            domain: (
                (least_seen / stiffest).ln() + log_gradient_resolution(),
                (total_weight * range.powi(3) / 48.0).ln() - log_gradient_resolution(),
            ),
            normalizer: 2.0 * ((knots[degree + 1] - knots[1]) / degree as f64).ln() - log_det,
        })
    }

    fn curve(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.rows
            .iter()
            .map(|(first, values)| {
                values.iter().enumerate().map(|(offset, value)| value * beta[first + offset]).sum()
            })
            .collect()
    }

    /// `None` where `G + λS` is not positive definite to working precision.
    fn evidence(&self, rho: f64) -> Option<Evidence> {
        let lambda = rho.exp();
        let penalty_rank = self.rhs.len() as f64 - 2.0;
        let mut root = &self.gram + &(&self.penalty * lambda);
        let log_det = factor(&mut root)?;
        let beta = solve(&root, &self.rhs);
        let misfit = self.response_energy - self.rhs.dot(&beta);
        let freedom = self.observations - 2.0;
        let scale = self.fixed_scale.unwrap_or(misfit / freedom);
        if !(scale > 0.0) {
            return None;
        }
        let misfit_term = match self.fixed_scale {
            Some(scale) => misfit / scale,
            None => freedom * (scale.ln() + 1.0),
        };
        Some(Evidence {
            rho,
            value: 0.5 * (misfit_term + log_det - penalty_rank * rho + self.normalizer),
            penalized: lambda * inner(&selected_inverse(&root), &self.penalty),
            roughness: quadratic(&self.penalty, &beta),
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
        let penalty_rank = self.rhs.len() as f64 - 2.0;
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

/// Replace `A` by its Cholesky factor `L` and return `ln|A|`.
fn factor(a: &mut Band) -> Option<f64> {
    let (size, width) = a.dim();
    let mut log_det = 0.0;
    for i in 0..size {
        for j in (0..width.min(i + 1)).rev() {
            let column = i - j;
            let known: f64 = (j + 1..width.min(i + 1)).map(|k| a[[i, k]] * a[[column, k - j]]).sum();
            let rest = a[[i, j]] - known;
            if j > 0 {
                a[[i, j]] = rest / a[[column, 0]];
            } else if rest > 0.0 {
                a[[i, 0]] = rest.sqrt();
                log_det += rest.ln();
            } else {
                return None;
            }
        }
    }
    Some(log_det)
}

/// `(LLᵀ)⁻¹b`.
fn solve(root: &Band, rhs: &Array1<f64>) -> Array1<f64> {
    let (size, width) = root.dim();
    let mut x = rhs.clone();
    for i in 0..size {
        let known: f64 = (1..width.min(i + 1)).map(|j| root[[i, j]] * x[i - j]).sum();
        x[i] = (x[i] - known) / root[[i, 0]];
    }
    for i in (0..size).rev() {
        let known: f64 = (1..width.min(size - i)).map(|j| root[[i + j, j]] * x[i + j]).sum();
        x[i] = (x[i] - known) / root[[i, 0]];
    }
    x
}

/// The band of `(LLᵀ)⁻¹`, by Takahashi's recurrence from the last column.
fn selected_inverse(root: &Band) -> Band {
    let (size, width) = root.dim();
    let mut inverse = Band::zeros((size, width));
    for column in (0..size).rev() {
        let below = width.min(size - column);
        for i in (0..below).rev() {
            let known: f64 = (1..below)
                .map(|k| root[[column + k, k]] * inverse[[column + i.max(k), i.abs_diff(k)]])
                .sum();
            let diagonal = if i == 0 { root[[column, 0]].recip() } else { 0.0 };
            inverse[[column + i, i]] = (diagonal - known) / root[[column, 0]];
        }
    }
    inverse
}

/// `tr(AB)` of two symmetric bands.
fn inner(a: &Band, b: &Band) -> f64 {
    2.0 * (a * b).sum() - a.column(0).dot(&b.column(0))
}

/// `xᵀAx`.
fn quadratic(a: &Band, x: &Array1<f64>) -> f64 {
    let (size, width) = a.dim();
    (0..size)
        .map(|i| {
            let row: f64 = (1..width.min(i + 1)).map(|j| 2.0 * a[[i, j]] * x[i - j]).sum();
            x[i] * (a[[i, 0]] * x[i] + row)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BSplineKnotPlacement;

    const DEGREE: usize = 3;

    fn covariate() -> Array1<f64> {
        Array1::from_shape_fn(400, |i| ((i as f64 + 0.5) * 0.618_033_988_749_895).fract())
    }

    fn equations(x: &Array1<f64>, data: &WorkingData<'_>, size: usize) -> NormalEquations {
        let knots =
            automatic_knot_vector(x.view(), size, BSplineKnotPlacement::Uniform, DEGREE).expect("knots");
        NormalEquations::new(x.view(), data, &knots, DEGREE).expect("every function is seen")
    }

    /// With all weight on the penalty every size fits the same straight line
    /// under the same prior, so their evidence is one number.
    #[test]
    fn the_straight_line_has_one_evidence_at_every_size() {
        let x = covariate();
        let response = x.mapv(|x| 1.0 + 2.0 * x + (40.0 * x).sin());
        let weights = x.mapv(|x| 1.0 + x);
        for scale in [None, Some(1.0)] {
            let data = WorkingData { response: response.view(), weights: weights.view(), scale };
            let at_the_line = |size: usize| {
                let equations = equations(&x, &data, size);
                equations.evidence(equations.domain.1).expect("positive definite").value
            };
            let first = at_the_line(8);
            for size in [17, 35, 71] {
                let value = at_the_line(size);
                assert!((value - first).abs() < 1e-5, "{size} knots: {value} against {first}");
            }
        }
    }

    /// The banded recurrences against the same quantities by their definitions.
    #[test]
    fn the_band_holds_the_inverse_and_the_determinant() {
        let x = covariate();
        let response = x.mapv(|x| (9.0 * x).sin());
        let weights = Array1::ones(x.len());
        let data = WorkingData { response: response.view(), weights: weights.view(), scale: None };
        let equations = equations(&x, &data, 8);
        let mut root = &equations.gram + &(&equations.penalty * 0.03);
        let size = root.nrows();
        let system = root.clone();
        let entry = |band: &Band, i: usize, j: usize| {
            if i.abs_diff(j) > DEGREE { 0.0 } else { band[[i.max(j), i.abs_diff(j)]] }
        };
        factor(&mut root).expect("positive definite");
        let inverse = selected_inverse(&root);
        for column in 0..size {
            let mut unit = Array1::zeros(size);
            unit[column] = 1.0;
            let solved = solve(&root, &unit);
            for row in 0..size {
                let product: f64 = (0..size).map(|k| entry(&system, row, k) * solved[k]).sum();
                assert!((product - unit[row]).abs() < 1e-9, "column {column}, row {row}: {product}");
                if row.abs_diff(column) <= DEGREE {
                    assert!((entry(&inverse, row, column) - solved[row]).abs() < 1e-9 * solved[column]);
                }
            }
        }
    }

    /// The search meets the lowest value a fine scan of `ρ` finds.
    #[test]
    fn the_search_finds_the_global_optimum() {
        let x = covariate();
        let weights = Array1::ones(x.len());
        for frequency in [0.0, 3.0, 60.0] {
            let response = x.mapv(|x| (frequency * x).sin() + 0.3 * (7919.0 * x).cos());
            let data = WorkingData { response: response.view(), weights: weights.view(), scale: None };
            let equations = equations(&x, &data, 35);
            let (low, high) = equations.domain;
            let scanned = (0..=4000)
                .filter_map(|i| equations.evidence(low + (high - low) * f64::from(i) / 4000.0))
                .fold(f64::INFINITY, |least, point| least.min(point.value));
            let found = equations.best_evidence().expect("identified").value;
            assert!(found <= scanned + 0.5 / 400.0, "frequency {frequency}: {found} above {scanned}");
        }
    }
}
