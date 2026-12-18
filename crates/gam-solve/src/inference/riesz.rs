//! Linear functionals `gᵀβ̂` of a penalized fit without the bias of its penalty.

use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_problem::bail_invalid_estim;
use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::model_types::EstimationError;

/// A functional of the fitted mean `m` that is linear in the coefficients.
pub enum SmoothFunctional<'a> {
    /// `mean_i w_i * d m(x_i) / d x_j`, represented by derivative-basis rows.
    AverageDerivative {
        derivative_design: ArrayView2<'a, f64>,
        weights: Option<ArrayView1<'a, f64>>,
    },
    /// `m(x_a) - m(x_b)`, represented by the two prediction design rows.
    Contrast {
        design_row_a: ArrayView1<'a, f64>,
        design_row_b: ArrayView1<'a, f64>,
    },
    /// `mean_i w_i * m(x_i)`, represented by value-basis rows.
    AverageValue {
        value_design: ArrayView2<'a, f64>,
        weights: Option<ArrayView1<'a, f64>>,
    },
}

impl SmoothFunctional<'_> {
    /// `g = dθ/dβ`.
    pub fn gradient(&self) -> Result<Array1<f64>, EstimationError> {
        match self {
            Self::AverageDerivative { derivative_design, weights } => {
                weighted_row_mean(*derivative_design, *weights, "average-derivative")
            }
            Self::Contrast { design_row_a, design_row_b } => {
                let (a, b) = (design_row_a, design_row_b);
                if a.is_empty() || a.len() != b.len() {
                    bail_invalid_estim!(
                        "Riesz contrast functional requires two non-empty design rows of equal \
                         length, got {} and {}",
                        a.len(),
                        b.len()
                    );
                }
                require_finite("contrast design rows", a.iter().chain(b))?;
                Ok(a - b)
            }
            Self::AverageValue { value_design, weights } => {
                weighted_row_mean(*value_design, *weights, "average-value")
            }
        }
    }
}

fn weighted_row_mean(
    rows: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    what: &str,
) -> Result<Array1<f64>, EstimationError> {
    let (n, p) = rows.dim();
    if n == 0 || p == 0 {
        bail_invalid_estim!("Riesz {what} functional requires non-empty basis rows, got {n}x{p}");
    }
    require_finite("basis rows", &rows)?;
    let mut total = n as f64;
    if let Some(weights) = weights {
        if weights.len() != n {
            bail_invalid_estim!("Riesz {what} needs {n} weights, got {}", weights.len());
        }
        require_finite("weights", &weights)?;
        total = weights.sum();
        if !(total.is_finite() && total > 0.0) {
            bail_invalid_estim!("Riesz {what} weights must have positive finite sum");
        }
    }
    let mut gradient = Array1::<f64>::zeros(p);
    for (index, row) in rows.rows().into_iter().enumerate() {
        gradient.scaled_add(weights.map_or(1.0, |weights| weights[index]) / total, &row);
    }
    Ok(gradient)
}

fn require_finite<'a>(
    what: &str,
    values: impl IntoIterator<Item = &'a f64>,
) -> Result<(), EstimationError> {
    if values.into_iter().any(|value| !value.is_finite()) {
        bail_invalid_estim!("Riesz {what} must be finite");
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct RieszDebiasReport {
    pub theta_plugin: f64,
    pub theta_onestep: f64,
    /// The standard error of `theta_onestep`.
    pub se: f64,
    pub penalty_bias: f64,
}

/// The estimate `θ̂ = gᵀβ̂` and the one-step estimate beside it.
///
/// With the Riesz representer `r = H⁻¹g` of the functional, for the penalized Hessian `H` and the
/// penalty `S`, the one-step estimate is `(g + S r)ᵀβ̂`, itself a linear functional of the fit.
/// Its influence at a row with the score `s_i = −∂ℓ_i/∂β` is `−n·s_iᵀH⁻¹(g + S r)`. The influence
/// of `g` alone omits the noise that the correction adds, so an interval built from it covers too
/// rarely.
pub fn debias_with_penalty(
    beta: ArrayView1<'_, f64>,
    functional_gradient: ArrayView1<'_, f64>,
    row_scores: ArrayView2<'_, f64>,
    penalized_hessian: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
) -> Result<RieszDebiasReport, EstimationError> {
    let (n, p) = (row_scores.nrows(), beta.len());
    if p == 0 || n < 2 {
        bail_invalid_estim!("Riesz debiasing needs coefficients and two rows, got {p} and {n}");
    }
    let square = (p, p);
    if functional_gradient.len() != p
        || row_scores.ncols() != p
        || penalized_hessian.dim() != square
        || penalty.dim() != square
    {
        bail_invalid_estim!(
            "Riesz input for {p} coefficients has a gradient of length {}, row scores {:?}, \
             a penalized Hessian {:?} and a penalty {:?}",
            functional_gradient.len(),
            row_scores.dim(),
            penalized_hessian.dim(),
            penalty.dim()
        );
    }
    require_finite("coefficients and gradient", beta.iter().chain(&functional_gradient))?;
    require_finite("row scores", &row_scores)?;
    require_finite("penalized Hessian and penalty", penalized_hessian.iter().chain(&penalty))?;
    let factor = penalized_hessian.to_owned().cholesky(Side::Lower).map_err(|error| {
        EstimationError::InvalidInput(format!(
            "Riesz representer requires SPD penalized Hessian: {error}"
        ))
    })?;

    let representer = factor.solvevec(&functional_gradient.to_owned());
    let theta_plugin = functional_gradient.dot(&beta);
    let penalty_bias = -representer.dot(&penalty.dot(&beta));
    let theta_onestep = theta_plugin - penalty_bias;

    let representer = factor.solvevec(&(&functional_gradient + &penalty.dot(&representer)));
    let rows = n as f64;
    let mut influence =
        Array1::from_shape_fn(n, |row| -rows * row_scores.row(row).dot(&representer));
    influence -= influence.sum() / rows;
    let se = (influence.dot(&influence) / (rows - 1.0)).sqrt() / rows.sqrt();
    require_finite("debiased estimate", &[theta_plugin, theta_onestep, penalty_bias, se])?;
    Ok(RieszDebiasReport { theta_plugin, theta_onestep, se, penalty_bias })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Axis, array};

    /// A line and two powers under a penalty, estimated from any response.
    struct Fit {
        x: Array2<f64>,
        penalty: Array2<f64>,
        gradient: Array1<f64>,
    }

    impl Fit {
        fn mean(&self, y: &Array1<f64>) -> (Array1<f64>, Array1<f64>, Array2<f64>) {
            let hessian = self.x.t().dot(&self.x) + &self.penalty;
            let factor = hessian.cholesky(Side::Lower).expect("a positive definite Hessian");
            let beta = factor.solvevec(&self.x.t().dot(y));
            (self.x.dot(&beta), beta, hessian)
        }

        fn debiased(&self, y: &Array1<f64>) -> RieszDebiasReport {
            let (mean, beta, hessian) = self.mean(y);
            let row_scores = &self.x * &(mean - y).insert_axis(Axis(1));
            debias_with_penalty(
                beta.view(),
                self.gradient.view(),
                row_scores.view(),
                hessian.view(),
                self.penalty.view(),
            )
            .expect("a one-step estimate")
        }
    }

    /// The one-step estimate is linear in the response, `Σ ℓ_i y_i`, so its influence at row `i`
    /// is `n·ℓ_i·(y_i − μ̂_i)`. The weights `ℓ_i` are the estimates from the unit responses.
    #[test]
    fn onestep_standard_error_is_that_of_the_onestep_estimate() {
        let n = 15;
        let fit = Fit {
            x: Array2::from_shape_fn((n, 4), |(i, j)| (i as f64 / 7.0 - 1.0).powi(j as i32)),
            penalty: array![
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 1.0],
                [0.0, 0.0, 1.0, 5.0]
            ],
            gradient: array![1.0, 0.3, 0.09, 0.027],
        };
        let y = Array1::from_shape_fn(n, |i| (1.7 * i as f64).sin());
        let report = fit.debiased(&y);
        let units = Array2::<f64>::eye(n);
        let weights = Array1::from_shape_fn(n, |i| {
            fit.debiased(&units.row(i).to_owned()).theta_onestep
        });
        assert!((weights.dot(&y) - report.theta_onestep).abs() < 1e-10);
        let influence = n as f64 * &weights * &(&y - &fit.mean(&y).0);
        let expected = influence.std(1.0) / (n as f64).sqrt();
        assert!((report.se - expected).abs() < 1e-10, "{} beside {expected}", report.se);
    }

    #[test]
    fn penalty_debiasing_reduces_average_derivative_bias_under_oversmoothing() {
        let n = 80;
        let at = |row: usize| row as f64 / (n - 1) as f64;
        let slopes = Array2::from_shape_fn((n, 3), |(row, power)| [0.0, 1.0, 2.0 * at(row)][power]);
        let weights = Array1::from_shape_fn(n, |row| 1.0 + 4.0 * at(row));
        let functional = SmoothFunctional::AverageDerivative {
            derivative_design: slopes.view(),
            weights: Some(weights.view()),
        };
        let fit = Fit {
            x: Array2::from_shape_fn((n, 3), |(row, power)| at(row).powi(power as i32)),
            penalty: Array2::from_diag(&array![0.0, 0.0, 0.1]),
            gradient: functional.gradient().expect("an average derivative"),
        };
        let truth = array![0.2, -0.4, 2.5];
        let report = fit.debiased(&fit.x.dot(&truth));
        let truth = fit.gradient.dot(&truth);
        let (plugin, onestep) = (report.theta_plugin - truth, report.theta_onestep - truth);
        assert!(onestep.abs() < 0.25 * plugin.abs(), "off by {onestep:e}, before by {plugin:e}");
        assert!(report.se.is_finite());
    }
}
