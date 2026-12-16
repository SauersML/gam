use super::*;

/// Gaussian location-scale predictor: two blocks (mean + log-sigma).
///
/// Predicts `mean = X_mu @ beta_mu` (identity link on mean) and
/// `sigma = response_scale · sigma_floor + exp(X_noise @ beta_noise + offset_noise)`.
///
/// `sigma_floor` is the standardized-response σ floor saved with the fit (the
/// response's recording-grid bound `δ/√12`, see
/// `gam_model_kernels::sigma_link::gaussian_resolution_sigma_floor`) and
/// `response_scale` maps it back to raw response units. The `exp(η)` term is
/// already in raw units (the persisted log-σ intercept is shifted by
/// `+ln(response_scale)` at fit time), so only the floor is scaled here — see
/// `GaussianLocationScalePredictor::compute_sigma`.
pub struct GaussianLocationScalePredictor {
    pub beta_mu: Array1<f64>,
    pub beta_noise: Array1<f64>,
    pub sigma_floor: f64,
    pub response_scale: f64,
    pub covariance: Option<Array2<f64>>,
    pub link_wiggle: Option<SavedLinkWiggleRuntime>,
}

/// Rows of `∂η/∂[β_μ, β_σ, β_w]` for `η = q + B(q)·β_w`, `q = X·β_μ + offset`.
///
/// This fit moves the warp index `q` with the location coefficients, so their
/// columns carry the warp slope `dη/dq = 1 + B'(q)·β_w`.
fn warped_location_gradient_rows(
    x: &Array2<f64>,
    index: &Array1<f64>,
    runtime: &SavedLinkWiggleRuntime,
    p_sigma: usize,
) -> Result<Array2<f64>, String> {
    let warp = runtime.design(index)?;
    let slope = runtime.derivative_q0(index)?.insert_axis(ndarray::Axis(1));
    let p_mu = x.ncols();
    let mut gradient = Array2::zeros((x.nrows(), p_mu + p_sigma + warp.ncols()));
    gradient.slice_mut(ndarray::s![.., ..p_mu]).assign(&(x * &slope));
    gradient.slice_mut(ndarray::s![.., p_mu + p_sigma..]).assign(&warp);
    Ok(gradient)
}

/// `sqrt(E[(floor + exp(Z))²])` for `Z ~ N(mean, variance)`. Form square
/// roots of all three nonnegative moment terms before combining them so a
/// representable SD is not lost when its variance overflows or underflows.
fn shifted_lognormal_root_second_moment(mean: f64, variance: f64, floor: f64) -> f64 {
    let exponential_sd = (mean + variance).exp();
    let cross_sd = if floor == 0.0 {
        0.0
    } else {
        (0.5 * std::f64::consts::LN_2 + 0.5 * floor.ln() + 0.5 * mean + 0.25 * variance)
            .exp()
    };
    floor.hypot(exponential_sd).hypot(cross_sd)
}

impl GaussianLocationScalePredictor {
    /// Reconstruct σ in raw response units from the persisted Scale-block
    /// coefficients.
    ///
    /// The persisted `beta_noise` is already in RAW response units:
    /// `rescale_gaussian_location_scale_to_raw` shifts the log-σ block intercept
    /// by `+ln(response_scale)`, so `η_noise = η_internal + ln(response_scale)`
    /// and `exp(η_noise) = response_scale · exp(η_internal)` already carries one
    /// factor of the response scale. The soft floor is the only piece still in
    /// standardized units — it sits *outside* the exp and cannot ride the
    /// intercept shift — so it alone is multiplied by `response_scale` here:
    ///
    ///   σ_raw = response_scale · sigma_floor + exp(η_noise)
    ///         = response_scale · (sigma_floor + exp(η_internal))
    ///         = response_scale · σ_internal.
    ///
    /// This applies **exactly one** factor of `response_scale` to the σ surface,
    /// matching the fit-side reconstruction (the #1874 equivariance test and the
    /// FFI). Multiplying the whole `(sigma_floor + exp(η_noise))` by
    /// `response_scale` would double-count it on the exp term (`response_scale²`),
    /// breaking response-scale equivariance of the reported σ (#1874/#1928).
    fn compute_sigma(
        &self,
        design_noise: &DesignMatrix,
        offset_noise: Option<&Array1<f64>>,
    ) -> Result<Array1<f64>, EstimationError> {
        let eta_noise = self.eta_noise(design_noise, offset_noise)?;
        let scaled_floor = self.response_scale * self.sigma_floor;
        Ok(eta_noise.mapv(|eta| {
            gam_model_kernels::sigma_link::logb_sigma_from_eta_scalar(scaled_floor, eta)
        }))
    }

    /// Log-σ linear predictor `η_s = X_noise β_noise + offset_noise`.
    fn eta_noise(
        &self,
        design_noise: &DesignMatrix,
        offset_noise: Option<&Array1<f64>>,
    ) -> Result<Array1<f64>, EstimationError> {
        let mut eta_noise = design_noise.dot(&self.beta_noise);
        if let Some(offset_noise) = offset_noise {
            if offset_noise.len() != eta_noise.len() {
                return Err(EstimationError::InvalidInput(format!(
                    "gaussian location-scale noise offset length mismatch: expected {}, got {}",
                    eta_noise.len(),
                    offset_noise.len()
                )));
            }
            eta_noise += offset_noise;
        }
        Ok(eta_noise)
    }

    /// Predictive observation-noise SD `sqrt(E[σ²])`, integrating the log-σ
    /// posterior instead of plugging in its mode.
    ///
    /// The future response is `Y = μ(β) + σ(β_s)·Z` with `Z ~ N(0,1)`
    /// independent of the posterior, so by the law of total variance
    /// `Var(Y) = Var(μ̂) + E[σ²]` — the cross term vanishes because `E[Z] = 0`.
    /// The interval engine adds `Var(μ̂) = mean_se²` itself, so the noise term
    /// it must receive is `E[σ²]`, not the plug-in `σ(m̂)²` (audit finding 6):
    /// with `η_s ~ N(0, 1)` the exact `E[σ²] ≈ e² ≈ 7.39` while the plug-in
    /// reports `1`.
    ///
    /// With `σ = f + exp(η_s)` (`f` the scaled floor) and the per-row posterior
    /// `η_s ~ N(m, v)`, the lognormal moments give exactly
    ///   `E[σ²] = f² + 2·f·exp(m + v/2) + exp(2m + 2v)`,
    /// which reduces to the plug-in `σ(m)²` only at an exact `v = 0`; a fit
    /// without covariance is refused, never read as `v = 0`. The SD is
    /// evaluated without forming an overflowing squared moment; `+inf` is
    /// returned only when the SD itself is outside the range.
    ///
    /// `v` is read from `backend`, the covariance the band's `Var(μ̂)` came
    /// from, so both terms of the law of total variance share one posterior
    /// (#4326).
    fn integrated_noise_sd(
        &self,
        input: &PredictInput,
        backend: &PredictionCovarianceBackend<'_>,
    ) -> Result<Array1<f64>, EstimationError> {
        let (eta_noise, log_sigma_var) = self.log_sigma_posterior(input, backend)?;
        let scaled_floor = self.response_scale * self.sigma_floor;
        Ok(Array1::from_shape_fn(eta_noise.len(), |i| {
            shifted_lognormal_root_second_moment(eta_noise[i], log_sigma_var[i], scaled_floor)
        }))
    }

    /// Posterior mean of the noise scale, `E[σ] = f + exp(m + v/2)` under the
    /// per-row log-σ posterior `η_s ~ N(m, v)` (`f` the scaled floor). A fit
    /// without covariance has no `v`, so it is refused rather than degraded to
    /// the plug-in `σ(m)`.
    fn posterior_mean_noise_scale(
        &self,
        input: &PredictInput,
    ) -> Result<Array1<f64>, EstimationError> {
        let covariance = self.covariance.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "Gaussian location-scale posterior σ moments integrate the log-σ posterior, \
                 but this model carries no coefficient covariance; refit with covariance"
                    .to_string(),
            )
        })?;
        let backend = PredictionCovarianceBackend::from_dense(covariance.view());
        let (eta_noise, log_sigma_var) = self.log_sigma_posterior(input, &backend)?;
        let scaled_floor = self.response_scale * self.sigma_floor;
        Ok(Array1::from_shape_fn(eta_noise.len(), |i| {
            gam_model_kernels::sigma_link::logb_sigma_posterior_mean_with_floor_scalar(
                scaled_floor,
                eta_noise[i],
                log_sigma_var[i],
            )
        }))
    }

    /// Per-row log-σ posterior `(m, v)`: the linear predictor and its variance
    /// from the Scale block of `backend`. A covariance is required: without it
    /// `v` does not exist, and reading it as zero would silently report the
    /// plug-in σ as the posterior moment.
    fn log_sigma_posterior(
        &self,
        input: &PredictInput,
        backend: &PredictionCovarianceBackend<'_>,
    ) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
        let design_noise = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "Gaussian location-scale prediction requires noise design matrix".to_string(),
            )
        })?;
        let eta_noise = self.eta_noise(design_noise, input.offset_noise.as_ref())?;
        let p_mu = self.beta_mu.len();
        let p_w = self.link_wiggle.as_ref().map_or(0, |w| w.beta.len());
        // Coefficient layout is `[mean | scale | wiggle]`, so the log-σ block
        // sits after the `p_mu` mean columns.
        let se = padded_design_standard_errors_from_backend(
            design_noise,
            backend,
            p_mu,
            p_w,
            "gaussian location-scale log-sigma uncertainty",
        )?;
        Ok((eta_noise, se.mapv(|s| s * s)))
    }

    fn eta_standard_error_from_backend(
        &self,
        input: &PredictInput,
        backend: &PredictionCovarianceBackend<'_>,
        eta_len: usize,
        p_mu: usize,
        p_sigma: usize,
        p_w: usize,
    ) -> Result<Array1<f64>, EstimationError> {
        let p_total = p_mu + p_sigma + p_w;
        if backend.nrows() != p_total {
            return Err(EstimationError::InvalidInput(format!(
                "gaussian location-scale covariance mismatch: expected parameter dimension {}, got {}",
                p_total,
                backend.nrows()
            )));
        }
        if let Some(runtime) = self.link_wiggle.as_ref() {
            let index = input.design.dot(&self.beta_mu) + &input.offset;
            linear_predictor_se_from_backend(backend, eta_len, |rows| {
                let x = design_row_chunk(&input.design, rows.clone())?;
                let index = index.slice(ndarray::s![rows]).to_owned();
                Ok(vec![warped_location_gradient_rows(&x, &index, runtime, p_sigma)?])
            })
        } else {
            padded_design_standard_errors_from_backend(
                &input.design,
                backend,
                0,
                p_sigma + p_w,
                "gaussian location-scale posterior mean",
            )
        }
    }
}

impl GaussianLocationScalePredictor {
    /// The covariance backend of a fit-backed pass over the full
    /// `[mean | scale | wiggle]` coefficient vector.
    fn pass_backend<'a>(
        &'a self,
        covariance: PassCovariance<'a>,
    ) -> Result<(PredictionCovarianceBackend<'a>, InferenceCovarianceMode), EstimationError> {
        let p_total = self.beta_mu.len()
            + self.beta_noise.len()
            + self.link_wiggle.as_ref().map_or(0, |w| w.beta.len());
        let label = match covariance.pass {
            PredictPass::FullUncertainty => "gaussian location-scale",
            PredictPass::PosteriorMean => "gaussian location-scale posterior mean",
        };
        covariance.backend(self.covariance.as_ref(), p_total, label)
    }

    /// Identity-link plug-in: η = X_μ β_μ (+ wiggle), mean == η.
    fn plugin_eta(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let eta_base = input.design.dot(&self.beta_mu) + &input.offset;
        if let Some(runtime) = self.link_wiggle.as_ref() {
            runtime.apply(&eta_base).map_err(EstimationError::from)
        } else {
            Ok(eta_base)
        }
    }
}

impl PredictionTransform for GaussianLocationScalePredictor {
    fn point_state(&self, input: &PredictInput) -> Result<LinearState, EstimationError> {
        let eta_base = input.design.dot(&self.beta_mu) + &input.offset;
        let eta = if let Some(runtime) = self.link_wiggle.as_ref() {
            runtime.apply(&eta_base).map_err(EstimationError::from)?
        } else {
            eta_base
        };
        // Gaussian identity link: mean == eta.
        let mean = eta.clone();
        let (eta_se, mean_se) = if let Some(covariance) = self.covariance.as_ref() {
            let p_mu = self.beta_mu.len();
            let p_sigma = self.beta_noise.len();
            let p_w = self.link_wiggle.as_ref().map_or(0, |w| w.beta.len());
            let backend = PredictionCovarianceBackend::from_dense(covariance.view());
            let eta_se = self.eta_standard_error_from_backend(
                input,
                &backend,
                eta.len(),
                p_mu,
                p_sigma,
                p_w,
            )?;
            (Some(eta_se.clone()), Some(eta_se))
        } else {
            (None, None)
        };
        Ok(LinearState {
            score_derivative: None,
            eta,
            mean,
            eta_se,
            mean_se,
            response_index: None,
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
        // Both fit-backed passes share the identity-link state: mean == eta and
        // the mean SE equals the η SE, computed from the fit-backed backend.
        let eta = self.plugin_eta(input)?;
        let p_mu = self.beta_mu.len();
        let p_sigma = self.beta_noise.len();
        let p_w = self.link_wiggle.as_ref().map_or(0, |w| w.beta.len());
        // Full uncertainty honors the requested covariance mode; posterior-mean
        // integration uses the conditional posterior.
        let (backend, covariance_source) = self.pass_backend(PassCovariance {
            fit,
            pass,
            mode: covariance_mode,
        })?;
        let eta_se =
            self.eta_standard_error_from_backend(input, &backend, eta.len(), p_mu, p_sigma, p_w)?;
        let mean = eta.clone();
        Ok(LinearState {
            score_derivative: None,
            eta,
            mean,
            eta_se: Some(eta_se.clone()),
            mean_se: Some(eta_se),
            response_index: None,
            covariance_source,
        })
    }

    fn response(&self, eta: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        Ok(eta.clone())
    }

    fn response_jacobian_rows(&self) -> Result<ResponseInterval, EstimationError> {
        // The response IS the linear predictor (identity link), so the
        // response interval is exactly the η interval: there is no transform
        // to apply.
        Ok(ResponseInterval::IdentityEta)
    }

    fn bounds(&self) -> ResponseBounds {
        ResponseBounds::UNBOUNDED
    }

    fn response_family(&self) -> ResponseFamily {
        ResponseFamily::Gaussian
    }

    fn observation_noise(
        &self,
        input: &PredictInput,
        covariance: PassCovariance<'_>,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        // The predictive band needs `E[σ²]` under the log-σ posterior, not the
        // plug-in σ(m̂) — see `integrated_noise_sd` — and under the same
        // covariance the pass's `Var(μ̂)` came from (#4326). The fitted σ
        // *surface* (plug-in) remains available through `predict_noise_scale`.
        let (backend, _) = self.pass_backend(covariance)?;
        self.integrated_noise_sd(input, &backend).map(Some)
    }
}

impl PredictableModel for GaussianLocationScalePredictor {
    fn predict_plugin_response(
        &self,
        input: &PredictInput,
    ) -> Result<PredictResult, EstimationError> {
        let eta = self.plugin_eta(input)?;
        let mean = eta.clone();
        Ok(PredictResult { eta, mean })
    }

    fn predict_with_uncertainty(
        &self,
        input: &PredictInput,
    ) -> Result<PredictionWithSE, EstimationError> {
        predict_with_uncertainty_generic(self, input)
    }

    fn predict_noise_scale(
        &self,
        input: &PredictInput,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        let design_noise = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "Gaussian location-scale prediction requires noise design matrix".to_string(),
            )
        })?;
        self.compute_sigma(design_noise, input.offset_noise.as_ref())
            .map(Some)
    }

    fn predict_posterior_mean_noise_scale(
        &self,
        input: &PredictInput,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        self.posterior_mean_noise_scale(input).map(Some)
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

#[cfg(test)]
mod tests {
    use super::*;
    use gam_models::wiggle::monotone_wiggle_basis_with_derivative_order;
    use ndarray::array;

    /// The warp index moves with the location coefficients in this model, so
    /// `∂η/∂β_μ` is not the bare design. Checked against central differences of
    /// the predictor rebuilt at each perturbed coefficient.
    #[test]
    fn warped_location_gradient_is_the_predictors_derivative() {
        let knots = array![-1.6, -1.6, -1.6, -1.6, -0.88, 0.04, 1.48, 2.4, 2.4, 2.4, 2.4];
        let width = monotone_wiggle_basis_with_derivative_order(array![0.0].view(), &knots, 3, 0)
            .expect("warp basis")
            .ncols();
        let runtime = SavedLinkWiggleRuntime {
            knots: knots.to_vec(),
            degree: 3,
            penalty_metadata: None,
            beta: (0..width).map(|j| 0.35 + 0.11 * j as f64).collect(),
            frozen_index_beta: None,
        };
        let x = array![[1.0, -0.60], [1.0, -0.20], [1.0, 0.15], [1.0, 0.55], [1.0, 0.90]];
        let offset = array![0.05, -0.10, 0.00, 0.20, -0.15];
        let beta = array![0.30, 0.85];
        let eta = |beta: &Array1<f64>| runtime.apply(&(x.dot(beta) + &offset)).expect("predictor");
        let index = x.dot(&beta) + &offset;
        let gradient = warped_location_gradient_rows(&x, &index, &runtime, 3).expect("gradient");
        assert_eq!(gradient.dim(), (5, 2 + 3 + width));
        assert!(gradient.slice(ndarray::s![.., 2..5]).iter().all(|&v| v == 0.0));
        let h = 1e-6;
        for column in 0..2 {
            let mut step = Array1::zeros(2);
            step[column] = h;
            let central = (eta(&(&beta + &step)) - eta(&(&beta - &step))) / (2.0 * h);
            for row in 0..5 {
                let error = (gradient[[row, column]] - central[row]).abs();
                assert!(error < 1e-6, "row {row} column {column}: off by {error:.3e}");
            }
        }
    }

    #[test]
    fn gaussian_noise_sd_retains_extreme_finite_standard_deviations() {
        // A zero posterior variance makes the conditional noise SD exactly
        // floor+exp(mean), even when its square lies outside the float range.
        for mean in [-400.0_f64, 400.0] {
            for floor in [0.0, 0.25, (-401.0_f64).exp()] {
                let expected = floor + mean.exp();
                let actual = shifted_lognormal_root_second_moment(mean, 0.0, floor);
                assert!((actual / expected - 1.0).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn gaussian_noise_sd_matches_lognormal_moments_with_uncertainty() {
        let mean = 0.3_f64;
        let variance = 0.4_f64;
        let floor = 0.2_f64;
        let expected = (floor * floor
            + 2.0 * floor * (mean + 0.5 * variance).exp()
            + (2.0 * mean + 2.0 * variance).exp())
        .sqrt();
        let actual = shifted_lognormal_root_second_moment(mean, variance, floor);
        assert!((actual / expected - 1.0).abs() < 1e-14);
        assert_eq!(
            shifted_lognormal_root_second_moment(800.0, 0.0, 0.0),
            f64::INFINITY
        );
    }
}
