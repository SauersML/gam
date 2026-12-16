//! One coefficient block of a model, `q = X·β + offset`, and the link warp a mean block may carry:
//! `η = q + B(u)·β_w` at the warp's frozen index `u = q + X·s` (gam#2141).

use crate::PredictInput;
use crate::linalg::block_gradient;
use gam_linalg::matrix::DesignMatrix;
use gam_linalg::utils::predict_gam_dimension_mismatch_message;
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_problem::EstimationError;
use ndarray::{Array1, Array2, Axis, s};
use std::ops::Range;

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
        let index = warp.warp_index(&base, self.design)?;
        Ok(warp.apply_with_index(&base, &index)?)
    }

    /// `∂η/∂β` at `rows`, over a coefficient vector of `width` entries that the mean block leads and
    /// the warp's block ends.
    ///
    /// The warp's index moves with the mean coefficients, so their columns are
    /// `diag(1 + B'(u)·β_w)·X`, not the `X` that reproduces `η` at the fitted index. The warp's own
    /// columns are `B(u)`.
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
        let base = design.dot(self.beta) + &self.offset.slice(s![rows]);
        let index = warp.warp_index(&base, &design)?;
        let slope = warp.derivative_q0(&index)?;
        gradient *= &slope.insert_axis(Axis(1));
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
