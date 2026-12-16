use super::*;
use gam_math::probability::{normal_pdf, standard_normal_quantile};

fn bernoulli_eta_standard_error_from_covariance(
    predictor: &BernoulliMarginalSlopePredictor,
    input: &PredictInput,
    covariance: &Array2<f64>,
) -> Result<Array1<f64>, EstimationError> {
    let backend = PredictionCovarianceBackend::from_dense(covariance.view());
    bernoulli_eta_standard_error_from_backend(predictor, input, &backend)
}

fn bernoulli_eta_standard_error_from_backend(
    predictor: &BernoulliMarginalSlopePredictor,
    input: &PredictInput,
    backend: &PredictionCovarianceBackend<'_>,
) -> Result<Array1<f64>, EstimationError> {
    let theta = predictor.theta();
    linear_predictor_se_from_backend(backend, input.design.nrows(), |rows| {
        let chunk_input = slice_predict_input(input, rows).map_err(|e| e.to_string())?;
        let (_, grad) = predictor
            .final_eta_and_gradient_from_theta(&chunk_input, &theta, true)
            .map_err(|e| e.to_string())?;
        let grad = grad.ok_or_else(|| {
            "bernoulli marginal-slope analytic predictor gradient was not produced".to_string()
        })?;
        Ok(vec![grad])
    })
}

/// The response-scale point `E_θ[Φ(η(θ))]` under `θ ~ N(θ̂, V)`, with its derivative in the score
/// column beside it.
///
/// The linear predictor is anchored: `η = a(q, b) + s·b·z`, with `a = c(b)·q` under the
/// standard-normal latent law and the root of the calibration equation under a declared empirical
/// one. `q = X·β_q` and `b = W·β_b` are affine in `θ`, so their joint law is exactly bivariate
/// Gaussian, and a draw moves `q`, `b` and the anchor. The point integrates `Φ(η(q, b))` over that
/// law by adaptive Gauss–Hermite quadrature with the anchor re-solved at every node. The derivative
/// `E[φ(η)·∂η/∂z]` accumulates at the same nodes, `∂η/∂z = s·b·∂ζ/∂z` because the anchor never reads
/// the row's own score; a fitted score map that is not differentiable has none.
///
/// Under a score warp, a link deviation or a residual repair block the anchor reads more of `θ` than
/// `(q, b)` (gam#2924). The point is then `Φ(η̂/√(1 + gᵀVg))`, first order in `θ`, with `g` the
/// complete sensitivity `eta_se` was built from, and no derivative is reported.
fn posterior_mean_and_score_derivative(
    predictor: &BernoulliMarginalSlopePredictor,
    input: &PredictInput,
    eta: &Array1<f64>,
    eta_se: &Array1<f64>,
    backend: &PredictionCovarianceBackend<'_>,
) -> Result<(Array1<f64>, Option<ScoreDerivative>), EstimationError> {
    if predictor.has_flexible_runtime() || predictor.has_residual_repair() {
        let strategy =
            strategy_for_family(predictor.likelihood_family(), Some(&predictor.base_link));
        let mean = PREDICT_QUADRATURE_CONTEXT.with(|quadctx| {
            eta.iter()
                .zip(eta_se)
                .map(|(&eta_i, &se)| strategy.posterior_mean(quadctx, eta_i, se))
                .collect::<Result<Array1<f64>, _>>()
        })?;
        return Ok((mean, None));
    }
    let kernels = predictor.anchored_row_kernels(input)?;
    let (q, b) = predictor.anchored_primaries(input, &predictor.theta())?;
    let design_slope = input.design_noise.as_ref().ok_or_else(|| {
        EstimationError::InvalidInput(
            "bernoulli marginal-slope prediction requires slope design".to_string(),
        )
    })?;
    let (var_q, var_b, cov_qb) = project_two_block_linear_predictor_covariance(
        &input.design,
        design_slope,
        backend,
        predictor.beta_marginal.len(),
        predictor.beta_slope.len(),
        "bernoulli marginal-slope posterior mean",
    )?;
    let eta_z_per_slope: Option<Vec<f64>> =
        kernels.iter().map(|kernel| kernel.eta_raw_score_derivative_per_slope()).collect();
    let rows: Vec<(f64, f64)> = (0..eta.len())
        .into_par_iter()
        .map(|i| {
            let per_slope = eta_z_per_slope.as_ref().map(|per_slope| per_slope[i]);
            PREDICT_QUADRATURE_CONTEXT.with(|quadctx| {
                projected_bivariate_posterior_mean_result(
                    quadctx,
                    [q[i], b[i]],
                    [[var_q[i], cov_qb[i]], [cov_qb[i], var_b[i]]],
                    |q_node, b_node| {
                        let eta_node = kernels[i].eta(q_node, b_node)?;
                        let mean_z = per_slope
                            .map_or(0.0, |per_slope| normal_pdf(eta_node) * per_slope * b_node);
                        Ok((normal_cdf(eta_node), mean_z))
                    },
                )
            })
        })
        .collect::<Result<_, EstimationError>>()?;
    let (mean, mean_z): (Vec<f64>, Vec<f64>) = rows.into_iter().unzip();
    if eta_z_per_slope.is_none() {
        return Ok((Array1::from(mean), None));
    }
    let probit = mean
        .iter()
        .zip(&mean_z)
        .map(|(&p, &p_z)| {
            if p > 0.0 && p < 1.0 {
                standard_normal_quantile(p)
                    .map(|probit_p| p_z / normal_pdf(probit_p))
                    .map_err(EstimationError::InvalidInput)
            } else {
                Ok(f64::NAN)
            }
        })
        .collect::<Result<Array1<f64>, _>>()?;
    let derivative = ScoreDerivative {
        mean: Array1::from(mean_z),
        probit,
    };
    Ok((Array1::from(mean), Some(derivative)))
}

impl PredictionTransform for BernoulliMarginalSlopePredictor {
    fn point_state(&self, input: &PredictInput) -> Result<LinearState, EstimationError> {
        let eta = self.final_eta_from_theta(input, &self.theta())?;
        let mean = self.mean_from_eta(&eta)?;
        let (eta_se, mean_se) = if let Some(covariance) = self.covariance.as_ref() {
            let theta = self.theta();
            if covariance.nrows() != theta.len() || covariance.ncols() != theta.len() {
                return Err(EstimationError::InvalidInput(format!(
                    "bernoulli marginal-slope covariance dimension mismatch: expected {}x{}, got {}x{}",
                    theta.len(),
                    theta.len(),
                    covariance.nrows(),
                    covariance.ncols()
                )));
            }
            let eta_se = bernoulli_eta_standard_error_from_covariance(self, input, covariance)?;
            let mean_se = eta_se.clone() * self.mean_derivative_from_eta(&eta)?;
            (Some(eta_se), Some(mean_se))
        } else {
            (None, None)
        };
        Ok(LinearState {
            score_derivative: None,
            eta,
            mean,
            eta_se,
            mean_se,
            covariance_source: InferenceCovarianceMode::Conditional,
        })
    }

    fn linear_state(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
        pass: PredictPass,
        covariance_mode: InferenceCovarianceMode,
    ) -> Result<LinearState, EstimationError> {
        let eta = self.final_eta_from_theta(input, &self.theta())?;
        match pass {
            PredictPass::FullUncertainty => {
                // Select the covariance the caller requested (conditional vs.
                // smoothing-corrected) instead of always using the conditional
                // backend, and report which was used.
                let (backend, covariance_source) = fit.select_uncertainty_backend(
                    self.theta().len(),
                    covariance_mode,
                    "bernoulli marginal-slope",
                )?;
                let eta_se = bernoulli_eta_standard_error_from_backend(self, input, &backend)?;
                let mean = self.mean_from_eta(&eta)?;
                let mean_se = eta_se.clone() * self.mean_derivative_from_eta(&eta)?;
                Ok(LinearState {
                    score_derivative: None,
                    eta,
                    mean,
                    eta_se: Some(eta_se),
                    mean_se: Some(mean_se),
                    covariance_source,
                })
            }
            PredictPass::PosteriorMean => {
                // Posterior-mean integration uses the conditional posterior.
                let backend = require_posterior_mean_backend(
                    fit,
                    self.covariance.as_ref(),
                    self.theta().len(),
                    "bernoulli marginal-slope posterior mean",
                )?;
                let eta_se = bernoulli_eta_standard_error_from_backend(self, input, &backend)?;
                let (mean, score_derivative) =
                    posterior_mean_and_score_derivative(self, input, &eta, &eta_se, &backend)?;
                // Response-scale delta-method SE: SE(μ) = |dμ/dη|·SE(η). The
                // η-scale SE alone lives on the link scale and must never be
                // reported as a probability-scale SE.
                let mean_se = eta_se.clone() * self.mean_derivative_from_eta(&eta)?;
                Ok(LinearState {
                    score_derivative,
                    eta,
                    mean,
                    eta_se: Some(eta_se),
                    mean_se: Some(mean_se),
                    covariance_source: InferenceCovarianceMode::Conditional,
                })
            }
        }
    }

    fn response(&self, eta: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        self.mean_from_eta(eta)
    }

    fn response_jacobian_rows(&self) -> Result<ResponseInterval, EstimationError> {
        // The η endpoints go through the marginal-slope response map `Φ(η)`,
        // defined on the whole line.
        Ok(ResponseInterval::TransformEta(EtaDomain::Unrestricted))
    }

    fn bounds(&self) -> ResponseBounds {
        ResponseBounds::for_family(&self.likelihood_family().response)
    }

    fn response_family(&self) -> ResponseFamily {
        self.likelihood_family().response.clone()
    }
}

impl PredictableModel for BernoulliMarginalSlopePredictor {
    fn predict_plugin_response(
        &self,
        input: &PredictInput,
    ) -> Result<PredictResult, EstimationError> {
        predict_plugin_response_generic(self, input)
    }

    fn predict_with_uncertainty(
        &self,
        input: &PredictInput,
    ) -> Result<PredictionWithSE, EstimationError> {
        predict_with_uncertainty_generic(self, input)
    }

    fn predict_full_uncertainty(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
        options: &PredictUncertaintyOptions,
    ) -> Result<PredictUncertaintyResult, EstimationError> {
        predict_full_uncertainty_generic(self, input, fit, options)
    }

    fn predict_posterior_mean(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
        options: &PosteriorMeanOptions,
    ) -> Result<PredictPosteriorMeanResult, EstimationError> {
        predict_posterior_mean_generic(self, input, fit, options)
    }

}
