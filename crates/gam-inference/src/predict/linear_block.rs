//! One coefficient block of a model, `q = X·β + offset`, and the link warp a mean block may carry:
//! `η = q + B(u)·β_w`.
//!
//! The warp is read at `u = q`, which moves with `β`.

use crate::predict::PredictInput;
use crate::predict::linalg::block_gradient;
use gam_linalg::matrix::DesignMatrix;
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_problem::EstimationError;
use gam_terms::basis::BasisOptions;
use ndarray::{Array1, Array2, ArrayView1, Axis, s};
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
        let found = (self.offset.len(), self.beta.len());
        if found != (rows, columns) {
            return Err(EstimationError::InvalidInput(format!(
                "a design of {rows} rows and {columns} columns has an offset of length {} and {} \
                 coefficients",
                found.0, found.1
            )));
        }
        let base = self.design.dot(self.beta) + self.offset;
        let Some(warp) = self.warp else {
            return Ok(base);
        };
        let (basis, _) = warp_at(warp, &base)?;
        Ok(base + &basis.dot(&ArrayView1::from(&warp.beta)))
    }

    /// `∂η/∂β` at `rows`, over a coefficient vector of `width` entries that the mean block leads and
    /// the warp's block ends.
    ///
    /// The warp's columns are `B(u)` and the mean's `diag(1 + B'(u)·β_w)·X`.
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
        let (basis, slope) = warp_at(warp, &(design.dot(self.beta) + &offset))?;
        gradient *= &slope.insert_axis(Axis(1));
        gradient.slice_mut(s![.., width - warp.beta.len()..]).assign(&basis);
        Ok(gradient)
    }
}

/// The warp's basis `B(u)` at `index` and the slope `1 + B'(u)·β_w` of the whole link there.
///
/// The learned link of a standard fit never falls, but it may be level, which the check of a
/// location-scale warp refuses.
pub(crate) fn warp_at(
    warp: &SavedLinkWiggleRuntime,
    index: &Array1<f64>,
) -> Result<(Array2<f64>, Array1<f64>), EstimationError> {
    let basis = warp.constrained_basis(index, BasisOptions::value())?;
    let slope = if warp.centred {
        let slopes = warp.constrained_basis(index, BasisOptions::first_derivative())?;
        slopes.dot(&ArrayView1::from(&warp.beta)) + 1.0
    } else {
        warp.derivative_q0(index)?
    };
    Ok((basis, slope))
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

    /// Under the warp of a location-scale fit and the learned link of a standard one (gam#4630).
    #[test]
    fn the_gradient_follows_the_index_that_moves_with_the_mean_coefficients() {
        let monotone = array![-1.6, -1.6, -1.6, -1.6, -0.88, 0.04, 1.48, 2.4, 2.4, 2.4, 2.4];
        let width = monotone_wiggle_basis_with_derivative_order(array![0.0].view(), &monotone, 3, 0)
            .expect("a warp basis")
            .ncols();
        let warps = [
            SavedLinkWiggleRuntime {
                knots: monotone.to_vec(),
                degree: 3,
                beta: (0..width).map(|j| 0.35 + 0.11 * j as f64).collect(),
                centred: false,
            },
            SavedLinkWiggleRuntime {
                knots: (0..12).map(|knot| f64::from(knot) - 5.0).collect(),
                degree: 4,
                beta: vec![0.3, -0.2, 0.25, 0.1, -0.15],
                centred: true,
            },
        ];
        let x = array![[1.0, -0.60], [1.0, -0.20], [1.0, 0.15], [1.0, 0.55], [1.0, 0.90]];
        let (design, offset) = (DesignMatrix::from(x.clone()), array![0.05, -0.10, 0.00, 0.20, -0.15]);
        let beta = array![0.30, 0.85];
        for warp in &warps {
            let fitted = LinearBlock {
                design: &design,
                offset: &offset,
                beta: &beta,
                warp: Some(warp),
            };
            let width = 2 + 3 + warp.beta.len();
            let gradient = fitted.gradient(0..5, width).expect("a gradient");
            assert_eq!(gradient.dim(), (5, width));
            assert!(gradient.slice(s![.., 2..5]).iter().all(|&value| value == 0.0));
            let h = 1e-6;
            let mut bend = 0.0_f64;
            for column in (0..2).chain(5..width) {
                let eta = |step: f64| {
                    let (mut beta, mut warp) = (beta.clone(), warp.clone());
                    match column.checked_sub(5) {
                        None => beta[column] += step,
                        Some(own) => warp.beta[own] += step,
                    }
                    let moved = LinearBlock {
                        beta: &beta,
                        warp: Some(&warp),
                        ..fitted
                    };
                    moved.linear_predictor().expect("a predictor")
                };
                let central = (eta(h) - eta(-h)) / (2.0 * h);
                for row in 0..5 {
                    let error = (gradient[[row, column]] - central[row]).abs();
                    assert!(error < 1e-6, "row {row} column {column}: off by {error:.3e}");
                    if column < 2 {
                        bend = bend.max((x[[row, column]] - central[row]).abs());
                    }
                }
            }
            assert!(bend > 1e-2, "the warp is flat here, so the test shows nothing");
        }
    }
}
