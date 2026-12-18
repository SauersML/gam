//! Exact affine representation of a fitted standard-model linear predictor.
//!
//! A raw mean-block design is not, by itself, a predictor contract: ordinary
//! GAMs also carry a row offset, and the warp basis of a learned link moves with
//! the fitted index.  This module owns that distinction so frontends
//! expose one shape-stable object instead of inferring coefficient coordinates
//! or covariance frames from matrix dimensions.

use gam_linalg::matrix::DesignMatrix;
use gam_models::fit_orchestration::{FitFailure, WorkflowError};
use gam_models::inference::model::FittedModel;
use gam_models::survival::predict::fit_result_from_saved_model_for_prediction;
use gam_problem::BlockRole;
use ndarray::{Array1, Array2};

use crate::predict::PredictInput;
use crate::predict::linear_block::warp_at;

/// Named coordinate frame containing the coefficients multiplied by an
/// [`AffineDesign`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AffineCoefficientFrame {
    /// The complete coefficient vector of an ordinary standard GAM.
    Full,
    /// The complete saved `[Mean, LinkWiggle]` joint coefficient vector, with
    /// the link-wiggle basis evaluated at the fitted index.
    LinkWiggleJoint,
}

impl AffineCoefficientFrame {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::LinkWiggleJoint => "link_wiggle_joint",
        }
    }
}

/// Exact coefficient covariances in the same named frame as an
/// [`AffineDesign`].
///
/// The definitions stay separate because they answer different inferential
/// questions.  Absence is represented as `None`; no covariance definition is
/// ever substituted for another.
#[derive(Clone, Debug, Default)]
pub struct AffineCovariances {
    /// The centre of the posterior that has the conditional covariance. Under a curved link it is not
    /// the fitted coefficients, which are the posterior's mode. `None` where it could not be found.
    pub center: Option<Array1<f64>>,
    /// The centre of the one that has the smoothing-corrected covariance, the average over the
    /// smoothing parameters. `None` where it could not be found, and without that covariance.
    pub center_smoothing_corrected: Option<Array1<f64>>,
    /// Conditional Bayesian covariance `Vb = Var(beta | lambda_hat)`. Under a curved link it and the
    /// next are those of the normal nearest to the posterior, not the curvature at the mode.
    pub conditional: Option<Array2<f64>>,
    /// Smoothing-parameter-corrected Bayesian covariance `Vp`.
    pub smoothing_corrected: Option<Array2<f64>>,
    /// Frequentist sandwich covariance `Ve`.
    pub frequentist: Option<Array2<f64>>,
}

/// A self-contained fitted affine predictor `offset + matrix * coefficients`.
///
/// The predictor's derivative `J` in `coefficients` is `matrix` itself unless the
/// link is learned ([`Self::learned_link_gradient`]). `J · V · Jᵀ` with one of
/// `covariances` is a variance of `η`.
#[derive(Clone, Debug)]
pub struct AffineDesign {
    pub offset: Array1<f64>,
    pub matrix: DesignMatrix,
    pub coefficients: Array1<f64>,
    pub coefficient_frame: AffineCoefficientFrame,
    /// Covariances in exactly `coefficient_frame`; definitions are never
    /// silently substituted when one is unavailable.
    pub covariances: AffineCovariances,
    /// The number of mean columns of a fit with a learned link, and its slope at every row.
    learned_link: Option<(usize, Array1<f64>)>,
}

impl AffineDesign {
    /// `dη/d(coefficients)` of a fit with a learned link, from its `matrix` as a dense array;
    /// `None` for every other fit, where it is `matrix`.
    ///
    /// The mean coefficients move the index, and the link passes that on with its own slope.
    pub fn learned_link_gradient(&self, matrix: &Array2<f64>) -> Option<Array2<f64>> {
        let (mean_columns, slope) = self.learned_link.as_ref()?;
        let mut gradient = matrix.clone();
        let mut mean = gradient.slice_mut(ndarray::s![.., ..*mean_columns]);
        mean *= &slope.view().insert_axis(ndarray::Axis(1));
        Some(gradient)
    }
}

fn fitted_covariances(fit: &gam_solve::estimate::UnifiedFitResult) -> AffineCovariances {
    use gam_solve::model_types::InferenceCovarianceMode::{Conditional, SmoothingCorrected};

    let center = |mode| match fit.posterior_shift(mode) {
        Ok(Some(shift)) => Some(&fit.beta + shift),
        Ok(None) => Some(fit.beta.clone()),
        Err(_) => None,
    };
    let covariance = |mode, published: Option<&Array2<f64>>| match fit.posterior_root(mode) {
        Some(root) => Some(root.dot(&root.t())),
        None => published.cloned(),
    };
    let smoothing_corrected = covariance(SmoothingCorrected, fit.beta_covariance_corrected());
    AffineCovariances {
        center: center(Conditional),
        center_smoothing_corrected: smoothing_corrected.as_ref().and(center(SmoothingCorrected)),
        conditional: covariance(Conditional, fit.beta_covariance()),
        smoothing_corrected,
        frequentist: fit.beta_covariance_ve().cloned(),
    }
}

fn checked_affine_design(
    offset: Array1<f64>,
    matrix: DesignMatrix,
    coefficients: Array1<f64>,
    coefficient_frame: AffineCoefficientFrame,
    covariances: AffineCovariances,
) -> Result<AffineDesign, FitFailure> {
    if offset.len() != matrix.nrows() {
        return Err(FitFailure::input(format!(
            "affine design row mismatch: offset has {} rows but matrix has {}",
            offset.len(),
            matrix.nrows()
        )));
    }
    if coefficients.len() != matrix.ncols() {
        return Err(FitFailure::input(format!(
            "affine design coefficient mismatch in '{}' frame: matrix has {} columns but coefficient frame has {} entries",
            coefficient_frame.name(),
            matrix.ncols(),
            coefficients.len()
        )));
    }
    if let Some((row, value)) = offset
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(FitFailure::input(format!(
            "affine design offset is non-finite at row {row}: {value}"
        )));
    }
    if let Some((column, value)) = coefficients
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(FitFailure::input(format!(
            "affine design '{}' coefficient is non-finite at column {column}: {value}",
            coefficient_frame.name()
        )));
    }
    for (name, covariance) in [
        ("conditional", covariances.conditional.as_ref()),
        (
            "smoothing-corrected",
            covariances.smoothing_corrected.as_ref(),
        ),
        ("frequentist", covariances.frequentist.as_ref()),
    ] {
        let Some(covariance) = covariance else {
            continue;
        };
        if covariance.dim() != (coefficients.len(), coefficients.len()) {
            return Err(FitFailure::input(format!(
                "affine design {name} covariance in '{}' frame is {}x{}, expected {}x{}",
                coefficient_frame.name(),
                covariance.nrows(),
                covariance.ncols(),
                coefficients.len(),
                coefficients.len(),
            )));
        }
        if let Some(((row, column), value)) = covariance
            .indexed_iter()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(FitFailure::input(format!(
                "affine design {name} covariance in '{}' frame is non-finite at ({row}, {column}): {value}",
                coefficient_frame.name(),
            )));
        }
    }
    Ok(AffineDesign {
        offset,
        matrix,
        coefficients,
        coefficient_frame,
        covariances,
        learned_link: None,
    })
}

/// Build the exact fitted affine predictor for a standard saved model.
///
/// Ordinary standard GAMs return their model offset, full design, and full
/// coefficient frame.  Link-wiggle fits return the model offset, the joint
/// `[X, H(u)]` design, and the complete saved `[Mean, LinkWiggle]` coefficient
/// frame, for the warp basis `H` at the fitted index `u`. Keeping the mean block in the
/// matrix is essential: it lets the returned same-frame covariances represent
/// mean variance and mean--wiggle cross-covariance exactly.
pub(crate) fn fitted_standard_affine_design(
    model: &FittedModel,
    input: &PredictInput,
) -> Result<AffineDesign, WorkflowError> {
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let link_wiggle = model.saved_link_wiggle()?;

    match link_wiggle {
        None => {
            if fit.blocks.len() != 1 || fit.blocks[0].role != BlockRole::Mean {
                return Err(FitFailure::input(format!(
                    "ordinary standard affine design requires exactly one Mean coefficient block; got roles {:?}",
                    fit.blocks
                        .iter()
                        .map(|block| block.role)
                        .collect::<Vec<_>>()
                ))
                .into());
            }
            Ok(checked_affine_design(
                input.offset.clone(),
                input.design.clone(),
                fit.beta.clone(),
                AffineCoefficientFrame::Full,
                fitted_covariances(&fit),
            )?)
        }
        Some(runtime) => {
            if fit.blocks.len() != 2
                || fit.blocks[0].role != BlockRole::Mean
                || fit.blocks[1].role != BlockRole::LinkWiggle
            {
                return Err(FitFailure::input(format!(
                    "link-wiggle affine design requires fitted blocks in [Mean, LinkWiggle] order; got roles {:?}",
                    fit.blocks
                        .iter()
                        .map(|block| block.role)
                        .collect::<Vec<_>>()
                ))
                .into());
            }
            if runtime.beta.is_empty() {
                return Err(FitFailure::input(
                    "link-wiggle affine design has an empty saved prediction coefficient frame",
                )
                .into());
            }
            let wiggle_beta = &fit.blocks[1].beta;
            if runtime.beta.len() != wiggle_beta.len()
                || runtime
                    .beta
                    .iter()
                    .zip(wiggle_beta.iter())
                    .any(|(saved, fitted)| saved.to_bits() != fitted.to_bits())
            {
                return Err(FitFailure::input(
                    "link-wiggle affine design requires saved prediction coefficients to equal \
                     the fitted LinkWiggle block",
                )
                .into());
            }
            let index = input.design.dot(&fit.blocks[0].beta) + &input.offset;
            let (warp, slope) = warp_at(&runtime, &index)?;
            let joint = vec![input.design.clone(), DesignMatrix::from(warp)];
            let affine = checked_affine_design(
                input.offset.clone(),
                DesignMatrix::hstack(joint).map_err(FitFailure::input)?,
                fit.beta.clone(),
                AffineCoefficientFrame::LinkWiggleJoint,
                fitted_covariances(&fit),
            )?;
            let learned_link = Some((input.design.ncols(), slope));
            Ok(AffineDesign { learned_link, ..affine })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn checked_affine_design_rejects_frame_width_mismatch() {
        let error = checked_affine_design(
            array![0.0],
            DesignMatrix::from(array![[1.0, 2.0]]),
            array![0.5],
            AffineCoefficientFrame::LinkWiggleJoint,
            AffineCovariances::default(),
        )
        .expect_err("mismatched coefficient frame must fail")
        .to_string();
        assert!(error.contains("matrix has 2 columns"));
        assert!(error.contains("link_wiggle_joint"));
    }

    #[test]
    fn checked_affine_design_rejects_covariance_from_another_frame() {
        let error = checked_affine_design(
            array![0.0],
            DesignMatrix::from(array![[1.0, 2.0]]),
            array![0.5, -0.25],
            AffineCoefficientFrame::Full,
            AffineCovariances {
                center: None,
                conditional: Some(Array2::eye(1)),
                smoothing_corrected: None,
                frequentist: None,
            },
        )
        .expect_err("cross-frame covariance must fail")
        .to_string();
        assert!(error.contains("conditional covariance"));
        assert!(error.contains("1x1, expected 2x2"));
    }
}
