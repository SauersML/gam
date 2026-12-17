//! Independent Gaussian REML fits that share one penalty.
//!
//! Rows `row_offsets[k]..row_offsets[k + 1]` of the design, the response and the
//! weights are the data of fit `k`, and every fit selects its own smoothing
//! parameter. One fit is the case of a single segment.

use crate::estimate::EstimationError;
use crate::gaussian_reml::{
    GaussianRemlBackwardResult, GaussianRemlMultiResult,
    gaussian_reml_multi_closed_form_backward_from_fit, gaussian_reml_multi_closed_form_with_cache,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::ops::Range;

/// A numeric `by` factor: row `i` multiplies its design columns from
/// `first_column` on by `values[i]`.
///
/// A row with value zero is not an observation of the gated columns, so it is
/// left out of the fit. If it only lost its columns, its response would still
/// move the dispersion, and through it the smoothing parameter (#2031).
#[derive(Clone, Debug)]
pub struct Gate {
    pub values: Array1<f64>,
    pub first_column: usize,
}

#[derive(Clone, Debug)]
pub struct SegmentedGaussianReml {
    /// The design of the fits: gated if there is a gate.
    design: Array2<f64>,
    response: Array2<f64>,
    penalty: Array2<f64>,
    weights: Option<Array1<f64>>,
    row_offsets: Vec<usize>,
    /// The gate and the design before it.
    gate: Option<(Gate, Array2<f64>)>,
}

/// The derivatives of a scalar loss by the outputs of the fits. `None` is zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct SegmentCotangents<'a> {
    pub lambda: Option<ArrayView1<'a, f64>>,
    /// `(fits, columns, responses)`.
    pub coefficients: Option<ArrayView3<'a, f64>>,
    /// `(rows, responses)`.
    pub fitted: Option<ArrayView2<'a, f64>>,
    pub reml_score: Option<ArrayView1<'a, f64>>,
    pub edf: Option<ArrayView1<'a, f64>>,
}

/// The derivatives of the same loss by the inputs.
#[derive(Clone, Debug)]
pub struct SegmentedGradient {
    pub design: Array2<f64>,
    pub response: Array2<f64>,
    /// The sum over the fits.
    pub penalty: Array2<f64>,
    pub weights: Array1<f64>,
    pub gate: Option<Array1<f64>>,
}

impl SegmentedGaussianReml {
    pub fn new(
        x: Array2<f64>,
        y: Array2<f64>,
        penalty: Array2<f64>,
        weights: Option<Array1<f64>>,
        by: Option<Gate>,
        row_offsets: Vec<usize>,
    ) -> Result<Self, EstimationError> {
        let (n, p) = x.dim();
        require_shape("x", x.shape(), &[n, p.max(1)])?;
        require_shape("y", y.shape(), &[n, y.ncols().max(1)])?;
        require_shape("penalty", penalty.shape(), &[p, p])?;
        if let Some(weights) = &weights {
            require_shape("weights", weights.shape(), &[n])?;
        }
        if row_offsets.len() < 2
            || row_offsets[0] != 0
            || row_offsets[row_offsets.len() - 1] != n
            || !row_offsets.is_sorted()
        {
            crate::bail_invalid_estim!(
                "row_offsets must start at 0, never decrease and end at the number of rows, {n}"
            );
        }
        let mut problem = Self {
            design: x,
            response: y,
            penalty,
            weights,
            row_offsets,
            gate: None,
        };
        if let Some(gate) = by {
            require_shape("by", gate.values.shape(), &[n])?;
            if gate.first_column > p {
                crate::bail_invalid_estim!(
                    "by_start_col must be at most the number of columns, {p}; got {}",
                    gate.first_column
                );
            }
            problem.apply(gate);
        }
        Ok(problem)
    }

    fn apply(&mut self, gate: Gate) {
        let ungated = self.design.clone();
        for (mut row, &value) in self
            .design
            .slice_mut(s![.., gate.first_column..])
            .outer_iter_mut()
            .zip(&gate.values)
        {
            row *= value;
        }
        if gate.values.iter().any(|&value| value == 0.0) {
            let rows = gate.values.len();
            let weights = self.weights.get_or_insert_with(|| Array1::ones(rows));
            for (weight, &value) in weights.iter_mut().zip(&gate.values) {
                if value == 0.0 {
                    *weight = 0.0;
                }
            }
        }
        self.gate = Some((gate, ungated));
    }

    /// The number of fits.
    pub fn segments(&self) -> usize {
        self.row_offsets.len() - 1
    }

    /// The rows of fit `segment`.
    pub fn rows(&self, segment: usize) -> Range<usize> {
        self.row_offsets[segment]..self.row_offsets[segment + 1]
    }

    pub fn fit(&self, segment: usize) -> Result<GaussianRemlMultiResult, EstimationError> {
        let rows = self.rows(segment);
        gaussian_reml_multi_closed_form_with_cache(
            self.design.slice(s![rows.clone(), ..]),
            self.response.slice(s![rows.clone(), ..]),
            self.penalty.view(),
            self.weights.as_ref().map(|weights| weights.slice(s![rows])),
            None,
            None,
        )
    }

    /// Every fit, with `None` where the rows do not identify the coefficients.
    pub fn fit_all(&self) -> Result<Vec<Option<GaussianRemlMultiResult>>, EstimationError> {
        (0..self.segments())
            .into_par_iter()
            .map(|segment| {
                if self.rows(segment).is_empty() {
                    return Ok(None);
                }
                match self.fit(segment) {
                    Ok(fit) => Ok(Some(fit)),
                    Err(EstimationError::ModelIsUnidentified { .. }) => Ok(None),
                    Err(error) => Err(in_segment(segment, error)),
                }
            })
            .collect()
    }

    /// Pulls `cotangents` back through `fits`, the result of [`Self::fit_all`].
    /// Rows without a fit have a zero gradient.
    pub fn backward(
        &self,
        fits: &[Option<GaussianRemlMultiResult>],
        cotangents: SegmentCotangents<'_>,
    ) -> Result<SegmentedGradient, EstimationError> {
        let (n, p) = self.design.dim();
        let d = self.response.ncols();
        let count = self.segments();
        for (name, values) in [
            ("grad_lambda", cotangents.lambda),
            ("grad_reml_score", cotangents.reml_score),
            ("grad_edf", cotangents.edf),
        ] {
            if let Some(values) = values {
                require_shape(name, values.shape(), &[count])?;
            }
        }
        if let Some(values) = cotangents.coefficients {
            require_shape("grad_coefficients", values.shape(), &[count, p, d])?;
        }
        if let Some(values) = cotangents.fitted {
            require_shape("grad_fitted", values.shape(), &[n, d])?;
        }
        let parts = fits
            .iter()
            .enumerate()
            .filter_map(|(segment, fit)| Some((segment, fit.as_ref()?)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(segment, fit)| {
                self.segment_backward(segment, fit, cotangents)
                    .map(|part| (segment, part))
                    .map_err(|error| in_segment(segment, error))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut gradient = SegmentedGradient {
            design: Array2::zeros((n, p)),
            response: Array2::zeros((n, d)),
            penalty: Array2::zeros((p, p)),
            weights: Array1::zeros(n),
            gate: None,
        };
        for (segment, part) in parts {
            let rows = self.rows(segment);
            gradient
                .design
                .slice_mut(s![rows.clone(), ..])
                .assign(&part.grad_x);
            gradient
                .response
                .slice_mut(s![rows.clone(), ..])
                .assign(&part.grad_y);
            gradient
                .weights
                .slice_mut(s![rows])
                .assign(&part.grad_weights);
            gradient.penalty += &part.grad_penalty;
        }
        if let Some((gate, ungated)) = &self.gate {
            let mut by_gate = Array1::zeros(n);
            for (row, &value) in gate.values.iter().enumerate() {
                let mut slot = gradient.design.slice_mut(s![row, gate.first_column..]);
                by_gate[row] = slot.dot(&ungated.slice(s![row, gate.first_column..]));
                slot *= value;
            }
            gradient.gate = Some(by_gate);
        }
        Ok(gradient)
    }

    fn segment_backward(
        &self,
        segment: usize,
        fit: &GaussianRemlMultiResult,
        cotangents: SegmentCotangents<'_>,
    ) -> Result<GaussianRemlBackwardResult, EstimationError> {
        let rows = self.rows(segment);
        let scalar = |values: Option<ArrayView1<'_, f64>>| values.map_or(0.0, |v| v[segment]);
        gaussian_reml_multi_closed_form_backward_from_fit(
            self.design.slice(s![rows.clone(), ..]),
            self.response.slice(s![rows.clone(), ..]),
            self.penalty.view(),
            self.weights
                .as_ref()
                .map(|weights| weights.slice(s![rows.clone()])),
            fit,
            scalar(cotangents.lambda),
            cotangents
                .coefficients
                .as_ref()
                .map(|values| values.slice(s![segment, .., ..])),
            cotangents
                .fitted
                .as_ref()
                .map(|values| values.slice(s![rows, ..])),
            scalar(cotangents.reml_score),
            scalar(cotangents.edf),
        )
    }
}

/// Names the fit in the message of an error about its data.
fn in_segment(segment: usize, error: EstimationError) -> EstimationError {
    match error {
        EstimationError::InvalidInput(message) => {
            EstimationError::InvalidInput(format!("fit {segment}: {message}"))
        }
        other => other,
    }
}

fn require_shape(name: &str, shape: &[usize], expected: &[usize]) -> Result<(), EstimationError> {
    if shape != expected {
        crate::bail_invalid_estim!("{name} has shape {shape:?}, expected {expected:?}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: usize = 40;
    const OFFSETS: [usize; 4] = [0, 18, 18, ROWS];

    fn design() -> Array2<f64> {
        Array2::from_shape_fn((ROWS, 4), |(row, column)| {
            let t = row as f64 / ROWS as f64;
            [1.0, t - 0.5, (4.0 * t).sin(), (9.0 * t + 0.3).cos()][column]
        })
    }

    fn response() -> Array2<f64> {
        Array2::from_shape_fn((ROWS, 2), |(row, output)| {
            let t = row as f64 / ROWS as f64;
            let phase = output as f64;
            0.3 + t + (3.0 * t + phase).cos() + 0.2 * (31.0 * t + 0.7 * phase).sin()
        })
    }

    fn penalty() -> Array2<f64> {
        ndarray::array![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.6, 0.1, 0.0],
            [0.0, 0.1, 1.4, -0.2],
            [0.0, 0.0, -0.2, 2.5],
        ]
    }

    fn weights() -> Array1<f64> {
        Array1::from_shape_fn(ROWS, |row| 1.0 + 0.3 * (row as f64).sin())
    }

    fn gate() -> Gate {
        Gate {
            values: Array1::from_shape_fn(ROWS, |row| match row % 7 {
                3 => 0.0,
                _ => 0.8 + 0.4 * (0.5 * row as f64).cos(),
            }),
            first_column: 1,
        }
    }

    fn problem(by: Option<Gate>) -> SegmentedGaussianReml {
        SegmentedGaussianReml::new(
            design(),
            response(),
            penalty(),
            Some(weights()),
            by,
            OFFSETS.to_vec(),
        )
        .expect("a segmented problem")
    }

    #[test]
    fn every_segment_is_the_fit_of_its_own_rows() {
        let fits = problem(None).fit_all().expect("the fits");
        assert_eq!(fits.len(), 3);
        assert!(fits[1].is_none(), "a segment without rows has no fit");
        let (x, y, penalty, weights) = (design(), response(), penalty(), weights());
        for segment in [0, 2] {
            let rows = OFFSETS[segment]..OFFSETS[segment + 1];
            let alone = gaussian_reml_multi_closed_form_with_cache(
                x.slice(s![rows.clone(), ..]),
                y.slice(s![rows.clone(), ..]),
                penalty.view(),
                Some(weights.slice(s![rows])),
                None,
                None,
            )
            .expect("the fit of the segment's rows");
            let fit = fits[segment].as_ref().expect("a fit");
            assert_eq!(fit.lambda, alone.lambda);
            assert_eq!(fit.coefficients, alone.coefficients);
            assert_eq!(fit.fitted, alone.fitted);
        }
    }

    #[test]
    fn a_row_with_a_zero_gate_is_not_observed() {
        let gate = gate();
        let kept: Vec<usize> = (0..ROWS).filter(|&row| gate.values[row] != 0.0).collect();
        let mut gated = design();
        for row in 0..ROWS {
            for column in gate.first_column..gated.ncols() {
                gated[[row, column]] *= gate.values[row];
            }
        }
        let without_the_rows = SegmentedGaussianReml::new(
            gated.select(ndarray::Axis(0), &kept),
            response().select(ndarray::Axis(0), &kept),
            penalty(),
            Some(weights().select(ndarray::Axis(0), &kept)),
            None,
            vec![0, kept.len()],
        )
        .and_then(|problem| problem.fit(0))
        .expect("the fit without the rows");
        let with_the_rows = SegmentedGaussianReml::new(
            design(),
            response(),
            penalty(),
            Some(weights()),
            Some(gate),
            vec![0, ROWS],
        )
        .and_then(|problem| problem.fit(0))
        .expect("the gated fit");
        for (left, right) in with_the_rows
            .coefficients
            .iter()
            .zip(&without_the_rows.coefficients)
        {
            assert!((left - right).abs() < 1e-10, "{left} != {right}");
        }
        assert!((with_the_rows.reml_score - without_the_rows.reml_score).abs() < 1e-9);
    }

    #[test]
    fn a_segment_with_nothing_observed_has_no_fit_and_no_gradient() {
        let mut by = gate();
        by.values.slice_mut(s![OFFSETS[2]..]).fill(0.0);
        let problem = problem(Some(by));
        let fits = problem.fit_all().expect("the fits");
        assert!(fits[0].is_some() && fits[2].is_none());
        let ones = Array1::ones(3);
        let gradient = problem
            .backward(
                &fits,
                SegmentCotangents {
                    reml_score: Some(ones.view()),
                    ..SegmentCotangents::default()
                },
            )
            .expect("the gradient");
        assert!(gradient.response.slice(s![..OFFSETS[1], ..]).iter().any(|&g| g != 0.0));
        assert!(gradient.response.slice(s![OFFSETS[2].., ..]).iter().all(|&g| g == 0.0));
    }

    /// A loss that is linear in every output of every fit, and its derivatives.
    struct Loss {
        lambda: Array1<f64>,
        coefficients: ndarray::Array3<f64>,
        fitted: Array2<f64>,
        reml_score: Array1<f64>,
        edf: Array1<f64>,
    }

    impl Loss {
        fn new() -> Self {
            Self {
                lambda: ndarray::array![0.7, 0.0, -0.4],
                coefficients: ndarray::Array3::from_shape_fn((3, 4, 2), |(fit, column, output)| {
                    ((1 + fit + 3 * column + 7 * output) as f64).sin()
                }),
                fitted: Array2::from_shape_fn((ROWS, 2), |(row, output)| {
                    0.5 * ((2 * row + 5 * output) as f64).cos()
                }),
                reml_score: ndarray::array![0.3, 0.0, -0.8],
                edf: ndarray::array![-0.6, 0.0, 0.9],
            }
        }

        fn cotangents(&self) -> SegmentCotangents<'_> {
            SegmentCotangents {
                lambda: Some(self.lambda.view()),
                coefficients: Some(self.coefficients.view()),
                fitted: Some(self.fitted.view()),
                reml_score: Some(self.reml_score.view()),
                edf: Some(self.edf.view()),
            }
        }

        fn value(&self, problem: &SegmentedGaussianReml) -> f64 {
            let fits = problem.fit_all().expect("the perturbed fits");
            let mut value = 0.0;
            for (segment, fit) in fits.iter().enumerate() {
                let Some(fit) = fit else { continue };
                value += self.lambda[segment] * fit.lambda
                    + self.reml_score[segment] * fit.reml_score
                    + self.edf[segment] * fit.edf
                    + (&self.coefficients.slice(s![segment, .., ..]) * &fit.coefficients).sum()
                    + (&self.fitted.slice(s![problem.rows(segment), ..]) * &fit.fitted).sum();
            }
            value
        }
    }

    #[test]
    fn the_gradient_is_the_derivative_of_the_fits_by_every_input() {
        let loss = Loss::new();
        let base = problem(Some(gate()));
        let gradient = base
            .backward(&base.fit_all().expect("the fits"), loss.cotangents())
            .expect("the gradient");
        // One direction in every input. The penalty keeps its null space and the
        // gate its zeros: at a change of either the fit is not differentiable.
        let x = Array2::from_shape_fn((ROWS, 4), |(i, j)| ((i + 11 * j) as f64).sin());
        let y = Array2::from_shape_fn((ROWS, 2), |(i, j)| ((3 * i + j) as f64).cos());
        let mut s = penalty().mapv(|value| 0.3 * value);
        s[[1, 3]] = 0.2;
        s[[3, 1]] = 0.2;
        let w = Array1::from_shape_fn(ROWS, |i| 0.5 * ((5 * i) as f64).sin());
        let by = Array1::from_shape_fn(ROWS, |i| match gate().values[i] {
            0.0 => 0.0,
            _ => 0.5 * ((2 * i + 1) as f64).cos(),
        });
        let moved = |input: &str, step: f64| {
            let along = |name: &str| if name == input { step } else { 0.0 };
            let mut gate = gate();
            gate.values.scaled_add(along("by"), &by);
            let problem = SegmentedGaussianReml::new(
                design() + &x * along("x"),
                response() + &y * along("y"),
                penalty() + &s * along("penalty"),
                Some(weights() + &w * along("weights")),
                Some(gate),
                OFFSETS.to_vec(),
            )
            .expect("the perturbed problem");
            loss.value(&problem)
        };
        for (input, analytic) in [
            ("x", (&gradient.design * &x).sum()),
            ("y", (&gradient.response * &y).sum()),
            ("penalty", (&gradient.penalty * &s).sum()),
            ("weights", gradient.weights.dot(&w)),
            ("by", gradient.gate.as_ref().expect("a gate").dot(&by)),
        ] {
            let central = |h: f64| (moved(input, h) - moved(input, -h)) / (2.0 * h);
            let numeric = (4.0 * central(1e-3) - central(2e-3)) / 3.0;
            assert!(
                (analytic - numeric).abs() <= 1e-6 * numeric.abs().max(1.0),
                "{input}: the gradient gives {analytic}, differences of the fits {numeric}"
            );
        }
    }

    #[test]
    fn arguments_that_do_not_fit_together_are_named() {
        let refused = |offsets: Vec<usize>, weights: Array1<f64>, by: Option<Gate>| {
            SegmentedGaussianReml::new(
                design(),
                response(),
                penalty(),
                Some(weights),
                by,
                offsets,
            )
            .expect_err("a refusal")
            .to_string()
        };
        for offsets in [vec![0], vec![1, ROWS], vec![0, 9], vec![0, 20, 10, ROWS]] {
            assert!(refused(offsets, weights(), None).contains("row_offsets"));
        }
        let whole = || vec![0, ROWS];
        assert!(refused(whole(), Array1::ones(3), None).contains("weights has shape [3]"));
        let mut short = gate();
        short.values = Array1::ones(3);
        assert!(refused(whole(), weights(), Some(short)).contains("by has shape [3]"));
        let mut wide = gate();
        wide.first_column = 5;
        assert!(refused(whole(), weights(), Some(wide)).contains("by_start_col"));
    }
}
