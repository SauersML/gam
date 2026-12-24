//! The joint fit of the tangent coordinates of responses on a manifold.
//!
//! Row `i` of the design is `x_i`, with `K` columns, and `y_i` has `D` coordinates. The
//! coefficients `B`, one column for each coordinate, minimize
//!
//! ```text
//! Σ w_i (y_i − Bᵀx_i)ᵀ W_i (y_i − Bᵀx_i) + Σ λ_k tr(BᵀS_kB),
//! ```
//!
//! where the precision `W_i` is the identity unless one is given. All coordinates share the
//! strength `λ_k` of a penalty and the dispersion, and REML chooses them. So a rotation of the
//! coordinates rotates the fit.

use faer::Side;
use gam_linalg::faer_ndarray::{FaerArrayView, FaerCholesky, HouseholderQr};
use gam_linalg::matrix::DesignMatrix;
use gam_solve::estimate::EstimationError;
use gam_solve::gaussian_reml_multi_penalty::GaussianRemlMultiPenaltyProblem;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, Axis, s};

/// What [`fit_tangent_coordinates`] finds.
#[derive(Clone, Debug)]
pub struct TangentFit {
    /// `K × D`.
    pub coefficients: Array2<f64>,
    /// The covariance of the residuals of row `i` is `sigma2·(w_iW_i)⁻¹`.
    pub sigma2: f64,
    pub lambdas: Array1<f64>,
    /// The degrees of freedom that each penalty leaves its range, over all coordinates.
    pub edf_by_penalty: Array1<f64>,
    /// Minus the restricted log-likelihood of the coordinates.
    pub reml_score: f64,
    /// How far numerical error may have moved the smoothing criterion at `lambdas`. The criterion is
    /// `reml_score` without the constant that the weights and the precision add. This is an estimate:
    /// where columns of the design are nearly collinear the true error can be larger.
    pub criterion_error: f64,
}

/// Each penalty is the first column that it acts on and its matrix there. The weights are
/// positive: a row of weight zero is a deleted row.
pub fn fit_tangent_coordinates(
    design: &DesignMatrix,
    response: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    precision: Option<ArrayView3<'_, f64>>,
    penalties: &[(usize, Array2<f64>)],
) -> Result<TangentFit, EstimationError> {
    let (rows, dimension) = response.dim();
    let copies = if precision.is_some() { dimension } else { 1 };
    let width = copies * (design.ncols() * copies + dimension);
    let chunk = gam_linalg::utils::row_chunk_for_byte_budget(rows, width);
    fit_by_chunks(design, response, weights, precision, penalties, chunk)
}

fn fit_by_chunks(
    design: &DesignMatrix,
    response: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    precision: Option<ArrayView3<'_, f64>>,
    penalties: &[(usize, Array2<f64>)],
    chunk: usize,
) -> Result<TangentFit, EstimationError> {
    let columns = design.ncols();
    let (rows, dimension) = response.dim();
    // A precision mixes the coordinates. Then each has a copy of the design's columns, and `D`
    // rows with one response stand for one row with `D`.
    let copies = if precision.is_some() { dimension } else { 1 };
    let (joint_columns, responses) = (columns * copies, dimension / copies);

    // The triangle of the QR of the rows `√w_i·R_i·[I ⊗ x_iᵀ, y_i]`, where `R_iᵀR_i = W_i`.
    let mut root = Array2::<f64>::zeros((0, joint_columns + responses));
    let mut log_precision = 0.0;
    for start in (0..rows).step_by(chunk) {
        let end = (start + chunk).min(rows);
        let x = design
            .try_row_chunk(start..end)
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let above = root.nrows();
        let mut stacked = Array2::zeros((above + (end - start) * copies, root.ncols()));
        stacked.slice_mut(s![..above, ..]).assign(&root);
        for (slot, x) in x.outer_iter().enumerate() {
            let row = start + slot;
            let y = response.row(row);
            let scale = weights[row].sqrt();
            log_precision += dimension as f64 * weights[row].ln();
            let mut out = stacked.slice_mut(s![above + slot * copies.., ..]);
            let Some(precision) = &precision else {
                for (out, value) in out.row_mut(0).iter_mut().zip(x.iter().chain(y)) {
                    *out = scale * value;
                }
                continue;
            };
            let form = precision.index_axis(Axis(0), row);
            let factor = (&form + &form.t()).mapv(|value| 0.5 * value).cholesky(Side::Lower);
            let factor = factor
                .map_err(|error| {
                    EstimationError::InvalidInput(format!(
                        "the precision of the residuals must be positive definite on the tangent \
                         space, and that of row {row} is not: {error}"
                    ))
                })?
                .lower_triangular();
            for (mut out, factor) in out.outer_iter_mut().zip(factor.columns()) {
                for (coordinate, &entry) in factor.iter().enumerate() {
                    let first = coordinate * columns;
                    out.slice_mut(s![first..first + columns]).scaled_add(scale * entry, &x);
                    out[joint_columns] += scale * entry * y[coordinate];
                }
            }
            log_precision += 2.0 * factor.diag().iter().map(|entry| entry.ln()).sum::<f64>();
        }
        let qr = HouseholderQr::new(FaerArrayView::new(&stacked).as_ref());
        let triangle = qr.r();
        root = Array2::from_shape_fn((triangle.nrows(), triangle.ncols()), |(row, column)| {
            triangle[(row, column)]
        });
    }

    let joint_penalties: Vec<Array2<f64>> = penalties
        .iter()
        .map(|(first, matrix)| {
            let mut joint = Array2::zeros((joint_columns, joint_columns));
            for copy in 0..copies {
                let first = copy * columns + first;
                let range = first..first + matrix.nrows();
                joint.slice_mut(s![range.clone(), range]).assign(matrix);
            }
            joint
        })
        .collect();
    let (x, y) = root.view().split_at(Axis(1), joint_columns);
    let problem =
        GaussianRemlMultiPenaltyProblem::from_root(x, y, rows * copies, &joint_penalties)?;
    let fit = problem.fit(None)?;
    let responses = responses as f64;
    let residuals = &y - &x.dot(&fit.coefficients);
    let squares: f64 = residuals.iter().map(|residual| residual * residual).sum();
    let free = (rows * dimension) as f64 - responses * fit.evaluation.edf;
    Ok(TangentFit {
        coefficients: Array2::from_shape_fn((columns, dimension), |(column, coordinate)| {
            fit.coefficients[[(coordinate % copies) * columns + column, coordinate / copies]]
        }),
        sigma2: squares / free,
        edf_by_penalty: fit
            .evaluation
            .penalty_trace
            .indexed_iter()
            .map(|(penalty, trace)| responses * (problem.penalty_rank(penalty) as f64 - trace))
            .collect(),
        lambdas: fit.evaluation.lambdas,
        reml_score: fit.evaluation.reml_score - 0.5 * log_precision,
        criterion_error: fit.criterion_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_test_support::no_densify_design;
    use ndarray::{Array3, array};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, StandardNormal};

    const ROWS: usize = 40;
    const COLUMNS: usize = 7;

    /// A response of two coordinates on the first cosines, with one penalty on the bend and one
    /// on the slope.
    struct Fixture {
        design: Array2<f64>,
        response: Array2<f64>,
        weights: Array1<f64>,
        penalties: Vec<(usize, Array2<f64>)>,
    }

    impl Fixture {
        fn new() -> Self {
            let mut rng = StdRng::seed_from_u64(20261216);
            let at = |row: usize| (row as f64 + 0.5) / ROWS as f64;
            let design = Array2::from_shape_fn((ROWS, COLUMNS), |(row, column)| {
                (std::f64::consts::PI * column as f64 * at(row)).cos()
            });
            let response = Array2::from_shape_fn((ROWS, 2), |(row, coordinate)| {
                let noise: f64 = StandardNormal.sample(&mut rng);
                (5.0 * at(row) + coordinate as f64).sin() + 0.2 * noise
            });
            let bend = Array1::from_shape_fn(COLUMNS - 2, |column| (column as f64 + 2.0).powi(4));
            Self {
                design,
                response,
                weights: Array1::from_shape_fn(ROWS, |row| 0.5 + (row % 4) as f64),
                penalties: vec![(2, Array2::from_diag(&bend)), (1, array![[1.0]])],
            }
        }

        fn fit(&self, precision: Option<&Array3<f64>>, chunk: usize) -> TangentFit {
            fit_by_chunks(
                &no_densify_design(self.design.clone()),
                self.response.view(),
                self.weights.view(),
                precision.map(|precision| precision.view()),
                &self.penalties,
                chunk,
            )
            .expect("a fit")
        }
    }

    fn assert_near(a: &Array2<f64>, b: &Array2<f64>, tolerance: f64) {
        let gap = (a - b).fold(0.0_f64, |worst, gap| worst.max(gap.abs()));
        assert!(gap <= tolerance, "{gap:.1e} apart: {a} {b}");
    }

    fn every_row(form: Array2<f64>) -> Array3<f64> {
        Array3::from_shape_fn((ROWS, 2, 2), |(_, a, b)| form[[a, b]])
    }

    /// The identity as the precision takes the joint route to the same fit, and a factor on it is
    /// a unit of the dispersion.
    #[test]
    fn the_scale_of_the_precision_is_that_of_the_dispersion() {
        let fixture = Fixture::new();
        let plain = fixture.fit(None, ROWS);
        for scale in [1.0, 3.0] {
            let scaled = fixture.fit(Some(&every_row(scale * Array2::eye(2))), ROWS);
            assert_near(&scaled.coefficients, &plain.coefficients, 1.0e-6);
            assert!((scaled.sigma2 / (scale * plain.sigma2) - 1.0).abs() < 1.0e-6);
            for (scaled, plain) in scaled.lambdas.iter().zip(&plain.lambdas) {
                assert!((scaled / (scale * plain) - 1.0).abs() < 1.0e-3, "{scaled} {plain}");
            }
            for (scaled, plain) in scaled.edf_by_penalty.iter().zip(&plain.edf_by_penalty) {
                assert!((scaled - plain).abs() < 1.0e-3, "{scaled} {plain}");
            }
            // The density of the responses knows nothing of the unit.
            assert!((scaled.reml_score - plain.reml_score).abs() < 1.0e-6);
        }
    }

    /// At the strengths of the fit its coefficients solve the normal equations, written out here
    /// row by row, and the dispersion is the weighted square of the residuals.
    #[test]
    fn a_precision_of_its_own_for_each_row_weighs_the_residuals_of_that_row() {
        let fixture = Fixture::new();
        let mut precision = Array3::<f64>::zeros((ROWS, 2, 2));
        for (row, mut form) in precision.outer_iter_mut().enumerate() {
            let size = 1.0 + 0.1 * row as f64;
            form.assign(&array![[size, 0.02 * row as f64], [0.02 * row as f64, 2.0 / size]]);
        }
        let fit = fixture.fit(Some(&precision), ROWS);
        let mut slope = Array2::<f64>::zeros((COLUMNS, 2));
        let mut squares = 0.0;
        for (row, form) in precision.outer_iter().enumerate() {
            let x = fixture.design.row(row);
            let residual = &fixture.response.row(row) - &x.dot(&fit.coefficients);
            let pull = form.dot(&residual) * fixture.weights[row];
            squares += pull.dot(&residual);
            for (coordinate, &pull) in pull.iter().enumerate() {
                slope.column_mut(coordinate).scaled_add(pull, &x);
            }
        }
        for ((first, matrix), &lambda) in fixture.penalties.iter().zip(&fit.lambdas) {
            let range = *first..first + matrix.nrows();
            let pull = matrix.dot(&fit.coefficients.slice(s![range.clone(), ..]));
            slope.slice_mut(s![range, ..]).scaled_add(-lambda, &pull);
        }
        assert_near(&slope, &Array2::zeros((COLUMNS, 2)), 1.0e-9);
        // The constant of each coordinate has no penalty.
        let edf = 2.0 + fit.edf_by_penalty.sum();
        let expected = squares / ((2 * ROWS) as f64 - edf);
        assert!((fit.sigma2 / expected - 1.0).abs() < 1.0e-9, "{} {expected}", fit.sigma2);
    }

    #[test]
    fn the_size_of_the_chunks_does_not_matter() {
        let fixture = Fixture::new();
        for precision in [None, Some(every_row(array![[2.0, 0.5], [0.5, 1.0]]))] {
            let whole = fixture.fit(precision.as_ref(), ROWS);
            let pieces = fixture.fit(precision.as_ref(), 3);
            assert_near(&whole.coefficients, &pieces.coefficients, 1.0e-7);
            assert!((whole.reml_score - pieces.reml_score).abs() < 1.0e-8);
        }
    }

    #[test]
    fn a_precision_that_is_not_positive_is_refused_with_its_row() {
        let fixture = Fixture::new();
        let mut precision = every_row(Array2::eye(2));
        precision[[5, 1, 1]] = -1.0;
        let refused = fit_tangent_coordinates(
            &no_densify_design(fixture.design.clone()),
            fixture.response.view(),
            fixture.weights.view(),
            Some(precision.view()),
            &fixture.penalties,
        );
        let error = refused.expect_err("a negative precision").to_string();
        assert!(error.contains("that of row 5 is not"), "{error}");
    }
}
