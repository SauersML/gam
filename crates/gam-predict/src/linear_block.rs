//! One coefficient block of a model, `q = X·β + offset`, and the link warp a mean block may carry:
//! `η = q + B(u)·β_w`.
//!
//! A standard fit held the warp's index `u` fixed (gam#2141), so its `η` is linear in `[β, β_w]` and
//! its covariance belongs to that linear predictor. A Gaussian location-scale fit reads the warp at
//! `u = q`, which moves with `β`.

use crate::PredictInput;
use crate::linalg::block_gradient;
use gam_linalg::matrix::DesignMatrix;
use gam_linalg::utils::predict_gam_dimension_mismatch_message;
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_problem::EstimationError;
use ndarray::{Array1, Array2, Axis, s};
use std::ops::Range;

#[derive(Clone, Copy)]
pub(crate) struct LinearBlock<'a> {
    pub(crate) design: &'a DesignMatrix,
    pub(crate) offset: &'a Array1<f64>,
    pub(crate) beta: &'a Array1<f64>,
    pub(crate) warp: Option<&'a SavedLinkWiggleRuntime>,
}

impl LinearBlock<'_> {
    pub(crate) fn linear_predictor(&self) -> Result<Array1<f64>, EstimationError> {
        let (rows, columns) = (self.design.nrows(), self.design.ncols());
        if let Some(message) = predict_gam_dimension_mismatch_message(
            rows,
            columns,
            self.beta.len(),
            self.offset.len(),
        ) {
            return Err(EstimationError::InvalidInput(message));
        }
        let base = self.design.dot(self.beta) + self.offset;
        let Some(warp) = self.warp else {
            return Ok(base);
        };
        let share = match warp.frozen_index_beta {
            Some(_) => warp.contribution(&warp.frozen_index(self.design, self.offset)?)?,
            None => warp.contribution(&base)?,
        };
        Ok(base + &share)
    }

    /// `∂η/∂β` at `rows`, over a coefficient vector of `width` entries that the mean block leads and
    /// the warp's block ends.
    ///
    /// The warp's columns are `B(u)`. The mean's are `X` at a fixed index and
    /// `diag(1 + B'(u)·β_w)·X` at one that moves with the mean coefficients.
    pub(crate) fn gradient(
        &self,
        rows: Range<usize>,
        width: usize,
    ) -> Result<Array2<f64>, EstimationError> {
        let mut gradient = block_gradient(self.design, rows.clone(), 0, width)?;
        let Some(warp) = self.warp else {
            return Ok(gradient);
        };
        let columns = self.design.ncols();
        let design = DesignMatrix::from(gradient.slice(s![.., ..columns]).to_owned());
        let offset = self.offset.slice(s![rows]).to_owned();
        let index = if warp.frozen_index_beta.is_some() {
            warp.frozen_index(&design, &offset)?
        } else {
            let index = design.dot(self.beta) + &offset;
            gradient *= &warp.derivative_q0(&index)?.insert_axis(Axis(1));
            index
        };
        gradient
            .slice_mut(s![.., width - warp.beta.len()..])
            .assign(&warp.design(&index)?);
        Ok(gradient)
    }
}

/// The design of a model's second block: the scale of a location-scale model, the slope of a
/// marginal-slope one.
pub(crate) fn second_design(input: &PredictInput) -> Result<&DesignMatrix, EstimationError> {
    input.design_noise.as_ref().ok_or_else(|| {
        EstimationError::InvalidInput(
            "a prediction from a model with a second predictor needs its design".to_string(),
        )
    })
}

/// The linear predictor of a model's second block.
pub(crate) fn second_predictor(
    input: &PredictInput,
    beta: &Array1<f64>,
) -> Result<Array1<f64>, EstimationError> {
    let design = second_design(input)?;
    let zero = Array1::zeros(design.nrows());
    LinearBlock {
        design,
        offset: input.offset_noise.as_ref().unwrap_or(&zero),
        beta,
        warp: None,
    }
    .linear_predictor()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_models::wiggle::monotone_wiggle_basis_with_derivative_order;
    use ndarray::array;

    #[test]
    fn the_gradient_follows_an_index_that_moves_with_the_mean_coefficients() {
        let knots = array![-1.6, -1.6, -1.6, -1.6, -0.88, 0.04, 1.48, 2.4, 2.4, 2.4, 2.4];
        let width = monotone_wiggle_basis_with_derivative_order(array![0.0].view(), &knots, 3, 0)
            .expect("a warp basis")
            .ncols();
        let warp = SavedLinkWiggleRuntime {
            knots: knots.to_vec(),
            degree: 3,
            beta: (0..width).map(|j| 0.35 + 0.11 * j as f64).collect(),
            frozen_index_beta: None,
        };
        let x = array![[1.0, -0.60], [1.0, -0.20], [1.0, 0.15], [1.0, 0.55], [1.0, 0.90]];
        let (design, offset) = (DesignMatrix::from(x.clone()), array![0.05, -0.10, 0.00, 0.20, -0.15]);
        let beta = array![0.30, 0.85];
        let fitted = LinearBlock {
            design: &design,
            offset: &offset,
            beta: &beta,
            warp: Some(&warp),
        };
        let gradient = fitted.gradient(0..5, 2 + 3 + width).expect("a gradient");
        assert_eq!(gradient.dim(), (5, 2 + 3 + width));
        assert!(gradient.slice(s![.., 2..5]).iter().all(|&value| value == 0.0));
        let h = 1e-6;
        let mut slope = 0.0_f64;
        for column in 0..2 {
            let mut step = Array1::zeros(2);
            step[column] = h;
            let eta = |beta: Array1<f64>| {
                let moved = LinearBlock { beta: &beta, ..fitted };
                moved.linear_predictor().expect("a predictor")
            };
            let central = (eta(&beta + &step) - eta(&beta - &step)) / (2.0 * h);
            for row in 0..5 {
                let error = (gradient[[row, column]] - central[row]).abs();
                assert!(error < 1e-6, "row {row} column {column}: off by {error:.3e}");
                slope = slope.max((x[[row, column]] - central[row]).abs());
            }
        }
        assert!(slope > 1e-2, "the warp is flat here, so the test shows nothing");
    }
}
