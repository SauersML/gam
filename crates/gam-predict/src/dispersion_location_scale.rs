use super::*;

/// Dispersion location-scale predictor (#913): two blocks (mean + log-precision)
/// for the genuine-dispersion mean families — NegativeBinomial, Gamma, Beta and
/// Tweedie — fitted with a second `noise_formula` linear predictor on the
/// overdispersion channel.
///
/// Unlike the binomial-LS threshold-scale predictor, the mean channel is a plain
/// GLM mean through the family's inverse link (log for NB/Gamma/Tweedie, logit
/// for Beta):
///   eta_mu = X_mu @ beta_mu + offset
///   mean   = g^{-1}(eta_mu)
///
/// The log-precision channel `eta_d = X_noise @ beta_noise + offset_noise`
/// supplies `precision = exp(eta_d)` — `theta` for NB, the shape `nu` for Gamma,
/// `phi` for Beta, and `1/phi` for Tweedie — which combines with the predicted
/// mean to yield the observation-scale predictive standard deviation
/// `sqrt(Var(y | mean, precision))` per the family's mean–variance law. The
/// confidence interval on the mean is the delta-method propagation of the mean
/// block's joint-covariance slice through the inverse link.
pub(crate) struct DispersionLocationScalePredictor {
    pub beta_mu: Array1<f64>,
    pub beta_noise: Array1<f64>,
    /// Persisted location-scale likelihood: its `response` selects the
    /// mean–variance law and its link is the mean inverse link.
    pub likelihood: LikelihoodSpec,
    /// Resolved mean inverse link (log for NB/Gamma/Tweedie, logit for Beta).
    /// `None` falls back to the link carried by `likelihood`.
    pub inverse_link: Option<InverseLink>,
    pub covariance: Option<Array2<f64>>,
}

impl DispersionLocationScalePredictor {
    /// The covariance backend of a fit-backed pass over the `[mean | noise]`
    /// coefficient vector.
    fn pass_backend<'a>(
        &'a self,
        covariance: PassCovariance<'a>,
    ) -> Result<(PredictionCovarianceBackend<'a>, InferenceCovarianceMode), EstimationError> {
        let p_total = self.beta_mu.len() + self.beta_noise.len();
        let label = match covariance.pass {
            PredictPass::FullUncertainty => "dispersion location-scale",
            PredictPass::PosteriorMean => "dispersion location-scale posterior mean",
        };
        covariance.backend(self.covariance.as_ref(), p_total, label)
    }

    fn strategy(&self) -> ResolvedFamilyStrategy {
        strategy_for_family(self.likelihood.clone(), self.inverse_link.as_ref())
    }

    /// Mean linear predictor `eta_mu = X_mu @ beta_mu + offset`.
    fn eta_mean(&self, input: &PredictInput) -> Array1<f64> {
        input.design.dot(&self.beta_mu) + &input.offset
    }

    /// Log-precision linear predictor `eta_d = X_noise @ beta_noise +
    /// offset_noise` (before the exp map).
    fn eta_precision(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let design_noise = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "dispersion location-scale prediction requires noise design matrix".to_string(),
            )
        })?;
        let mut eta_d = design_noise.dot(&self.beta_noise);
        if let Some(offset_noise) = input.offset_noise.as_ref() {
            if offset_noise.len() != eta_d.len() {
                return Err(EstimationError::InvalidInput(format!(
                    "dispersion location-scale noise offset length mismatch: expected {}, got {}",
                    eta_d.len(),
                    offset_noise.len()
                )));
            }
            eta_d += offset_noise;
        }
        Ok(eta_d)
    }

    /// `precision = exp(eta_d)`, floored away from zero so the mean–variance
    /// law never divides by zero on underflow.
    fn precision(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        Ok(self
            .eta_precision(input)?
            .mapv(|v| v.exp().max(f64::MIN_POSITIVE)))
    }

    /// The family's conditional response variance `Var(Y | μ, precision)`.
    /// A response that is not a dispersion location-scale family has no such
    /// law here (a classification error upstream) and is refused.
    fn conditional_response_variance(
        response: &ResponseFamily,
        mu: f64,
        prec: f64,
    ) -> Result<f64, EstimationError> {
        let var = match response {
            ResponseFamily::NegativeBinomial { .. } => mu + mu * mu / prec,
            ResponseFamily::Gamma => mu * mu / prec,
            ResponseFamily::Beta { .. } => mu * (1.0 - mu) / (1.0 + prec),
            ResponseFamily::Tweedie { p } => mu.powf(*p) / prec,
            _ => {
                return Err(EstimationError::InvalidInput(format!(
                    "dispersion location-scale response variance: {response:?} is not a \
                     dispersion location-scale family"
                )));
            }
        };
        Ok(var.max(0.0))
    }

    /// `E[Var(Y | μ(η_μ), precision(η_d))]` under the joint per-row posterior
    /// of the two linear predictors — the observation-noise term of the law of
    /// total variance `Var(Y) = E[Var(Y|·)] + Var(μ̂)`. The interval engine adds
    /// `Var(μ̂) = mean_se²` itself, so handing it the plug-in
    /// `Var(Y | μ̂, preĉ)` understates the predictive spread whenever the mean
    /// or log-precision predictor is uncertain (audit finding 6) — e.g. the
    /// Gamma law `μ²/ν` at `η_d ~ N(m, v)` has `E[1/ν] = e^{v/2}/ν̂`, not
    /// `1/ν̂`, and the mean–precision posterior covariance enters through the
    /// joint integral.
    ///
    /// Integrated with the same projected bivariate quadrature the posterior
    /// means use, over the exact per-row 2×2 covariance of `(η_μ, η_d)` read
    /// from `backend` — the covariance the band's `Var(μ̂)` came from, so both
    /// terms of the law of total variance share one posterior (#4326). A pass
    /// with no posterior to supply is refused one level up, in
    /// `PassCovariance::backend`, so no caller can reach this integral with a
    /// zero covariance and have the plug-in law reported as the integrated
    /// noise.
    fn integrated_response_variance(
        &self,
        input: &PredictInput,
        backend: &PredictionCovarianceBackend<'_>,
    ) -> Result<Array1<f64>, EstimationError> {
        let eta_mu = self.eta_mean(input);
        let eta_d = self.eta_precision(input)?;
        if eta_mu.len() != eta_d.len() {
            return Err(EstimationError::InvalidInput(format!(
                "dispersion location-scale mean/precision length mismatch: {} vs {}",
                eta_mu.len(),
                eta_d.len()
            )));
        }
        let n = eta_mu.len();
        let response = &self.likelihood.response;
        let strategy = self.strategy();
        let design_noise = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "dispersion location-scale prediction requires noise design matrix".to_string(),
            )
        })?;
        let (var_mu, var_d, cov_md) = project_two_block_linear_predictor_covariance(
            &input.design,
            design_noise,
            backend,
            self.beta_mu.len(),
            self.beta_noise.len(),
            "dispersion location-scale observation noise",
        )?;
        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        let mut variance = Array1::<f64>::zeros(n);
        for i in 0..n {
            variance[i] = projected_bivariate_posterior_mean_result(
                &quadctx,
                [eta_mu[i], eta_d[i]],
                [
                    [var_mu[i].max(0.0), cov_md[i]],
                    [cov_md[i], var_d[i].max(0.0)],
                ],
                |t, d| {
                    let mu = strategy.inverse_link(t)?;
                    let prec = d.exp().max(f64::MIN_POSITIVE);
                    Self::conditional_response_variance(response, mu, prec)
                },
            )?
            .max(0.0);
        }
        Ok(variance)
    }

    /// Observation-scale predictive standard deviation `sqrt(Var(y))` from the
    /// predicted mean and precision, per the family's mean–variance law:
    ///   NegativeBinomial  Var = mu + mu^2 / theta,   theta     = exp(eta_d)
    ///   Gamma             Var = mu^2 / nu,            nu        = exp(eta_d)
    ///   Beta              Var = mu (1 - mu)/(1 + phi),phi       = exp(eta_d)
    ///   Tweedie(p)        Var = phi mu^p,             1/phi     = exp(eta_d)
    fn noise_sd(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let eta_mu = self.eta_mean(input);
        let mean = self.strategy().inverse_link_array(eta_mu.view())?;
        let precision = self.precision(input)?;
        if mean.len() != precision.len() {
            return Err(EstimationError::InvalidInput(format!(
                "dispersion location-scale mean/precision length mismatch: {} vs {}",
                mean.len(),
                precision.len()
            )));
        }
        let response = &self.likelihood.response;
        // The dispersion location-scale class only routes the four
        // overdispersion mean families; any other response is a classification
        // error upstream and is refused, exactly as the observation band does.
        let variance = (0..mean.len())
            .map(|i| Self::conditional_response_variance(response, mean[i], precision[i]))
            .collect::<Result<Array1<f64>, _>>()?;
        Ok(variance.mapv(f64::sqrt))
    }

    /// Mean-scale point + (covariance-derived) η and mean standard errors. The η
    /// SE is the mean block's joint-covariance slice (the noise/log-precision
    /// columns do not enter the mean linear predictor); the mean SE is the
    /// delta-method propagation through the inverse link.
    fn state_from_backend(
        &self,
        input: &PredictInput,
        backend: &PredictionCovarianceBackend<'_>,
    ) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
        let eta = self.eta_mean(input);
        let strategy = self.strategy();
        let (mean, dmu_deta) = inverse_link_mean_and_d1(&strategy, eta.view())?;
        // Mean block leads the coefficient layout `[mean | noise]`, so its
        // covariance slice needs no leading pad and is followed by the `p_d`
        // noise columns the mean linear predictor does not touch.
        let p_d = self.beta_noise.len();
        let eta_se = padded_design_standard_errors_from_backend(
            &input.design,
            backend,
            0,
            p_d,
            "dispersion location-scale",
        )?;
        let mean_se = delta_method_mean_se_from_d1(&dmu_deta, &eta_se);
        Ok((eta, mean, eta_se, mean_se))
    }
}

impl PredictionTransform for DispersionLocationScalePredictor {
    fn point_state(&self, input: &PredictInput) -> Result<LinearState, EstimationError> {
        let eta = self.eta_mean(input);
        let mean = self.strategy().inverse_link_array(eta.view())?;
        let (eta_se, mean_se) = if let Some(covariance) = self.covariance.as_ref() {
            let backend = PredictionCovarianceBackend::from_dense(covariance.view());
            let (_, _, eta_se, mean_se) = self.state_from_backend(input, &backend)?;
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
        let (backend, covariance_source) = self.pass_backend(PassCovariance {
            fit,
            pass,
            mode: covariance_mode,
        })?;
        let (eta, plugin_mean, eta_se, mean_se) = self.state_from_backend(input, &backend)?;
        let mean = match pass {
            // The full-uncertainty point is the inverse link of the
            // conditional η.
            PredictPass::FullUncertainty => plugin_mean,
            // The curved inverse link makes `E[g^{-1}(η)] ≠ g^{-1}(E[η])`, so the
            // posterior-mean point integrates the inverse link over the
            // conditional η posterior `η ~ N(eta, eta_se²)`.
            PredictPass::PosteriorMean => {
                let strategy = self.strategy();
                let quadctx = gam_solve::quadrature::QuadratureContext::new();
                eta.iter()
                    .zip(eta_se.iter())
                    .map(|(&e, &se)| strategy.posterior_mean(&quadctx, e, se))
                    .collect::<Result<Array1<f64>, _>>()?
            }
        };
        Ok(LinearState {
            score_derivative: None,
            eta,
            mean,
            eta_se: Some(eta_se),
            mean_se: Some(mean_se),
            response_index: None,
            covariance_source,
        })
    }

    fn response(&self, eta: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        self.strategy().inverse_link_array(eta.view())
    }

    fn response_jacobian_rows(&self) -> Result<ResponseInterval, EstimationError> {
        // Both passes transform the mean-block η endpoints through the
        // inverse link, so the band lies in the family's support.
        Ok(ResponseInterval::TransformEta(EtaDomain::of_spec(
            &self.likelihood,
        )?))
    }

    fn bounds(&self) -> ResponseBounds {
        ResponseBounds::for_family(&self.likelihood.response)
    }

    fn response_family(&self) -> ResponseFamily {
        self.likelihood.response.clone()
    }

    fn observation_noise(
        &self,
        input: &PredictInput,
        covariance: PassCovariance<'_>,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        // The predictive band needs `E[Var(Y|·)]` under the joint (η_μ, η_d)
        // posterior, not the plug-in law — see `integrated_response_variance` —
        // and under the same covariance the pass's `Var(μ̂)` came from (#4326).
        // The fitted noise *surface* (plug-in) remains available through
        // `predict_noise_scale`.
        let (backend, _) = self.pass_backend(covariance)?;
        Ok(Some(
            self.integrated_response_variance(input, &backend)?
                .mapv(f64::sqrt),
        ))
    }

    /// Skew-aware **equal-tailed** observation band for the dispersion
    /// location-scale skewed families (Gamma/NB/Beta/Tweedie), the two-block
    /// sibling of the standard-path `family_observation_band` (#817/#1193/#1194).
    ///
    /// A symmetric `μ ± z·√(SE(μ̂)² + σ(x)²)` band gets the width right but the
    /// *shape* wrong on a skewed response: each tail mis-covers (the upper tail
    /// under-covers ~2× on a right-skewed Gamma). This instead reads each row's
    /// own precision `φ(x) = exp(eta_d(x))`, forms the per-row response variance
    /// `Var(Y | μ(x), φ(x))` and the per-row family dispersion parameter, and
    /// builds the band from equal-tailed quantiles of a moment-matched predictive
    /// in the response's own family — exactly the single-block construction, with
    /// the scalar dispersion replaced by the fitted per-row `φ(x)`.
    fn observation_band(
        &self,
        input: &PredictInput,
        eta: &Array1<f64>,
        eta_se: &Array1<f64>,
        z_lower: &Array1<f64>,
        z_upper: &Array1<f64>,
        covariance: PassCovariance<'_>,
    ) -> Result<Option<(Array1<f64>, Array1<f64>)>, EstimationError> {
        let precision = self.precision(input)?;
        let response = &self.likelihood.response;
        let n = eta.len();
        if precision.len() != n || eta_se.len() != n {
            return Err(EstimationError::InvalidInput(format!(
                "dispersion location-scale observation band: {n} linear predictors against \
                 {} precisions and {} standard errors",
                precision.len(),
                eta_se.len()
            )));
        }
        // The per-row dispersion in the family's natural units (NB θ, Tweedie φ;
        // Gamma/Beta ignore it). The moment-matched predictive carries each row's
        // conditional law, widened by that row's posterior spread. The plug-in
        // dispersion selects the predictive *shape*; the integrated variance sets
        // its width.
        let mut dispersion = Array1::<f64>::zeros(n);
        for i in 0..n {
            let prec = precision[i];
            let disp = match response {
                ResponseFamily::NegativeBinomial { .. }
                | ResponseFamily::Gamma
                | ResponseFamily::Beta { .. } => prec,
                // Tweedie precision is `1/φ`, so `φ = 1/prec` enters the
                // compound-distribution quantile.
                ResponseFamily::Tweedie { .. } => 1.0 / prec.max(f64::MIN_POSITIVE),
                // Any other response is not a dispersion location-scale family;
                // leave the band to the symmetric driver.
                _ => return Ok(None),
            };
            dispersion[i] = disp;
        }
        // The predictive law's moments over the mean block's η posterior (#3140):
        // `E[μ]` and `Var(μ)` from one integral, and for Beta the complement's own
        // mean, which keeps its digits where μ rounds to one.
        let strategy = self.strategy();
        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        let mut mean = Array1::<f64>::zeros(n);
        let mut mean_variance = Array1::<f64>::zeros(n);
        for i in 0..n {
            let (m, v) = strategy.posterior_meanvariance(&quadctx, eta[i], eta_se[i])?;
            mean[i] = m;
            mean_variance[i] = v;
        }
        let complement = match response {
            ResponseFamily::Beta { .. } => Some(
                (0..n)
                    .map(|i| strategy.posterior_complement_mean(&quadctx, eta[i], eta_se[i]))
                    .collect::<Result<Array1<f64>, _>>()?,
            ),
            _ => None,
        };
        // `E[Var(Y | μ, φ)]` integrated over the joint (η_μ, η_d) posterior (see
        // `integrated_response_variance`; the plug-in law understates the band
        // wherever the scale predictor is uncertain, audit finding 6), under the
        // covariance `eta_se` came from (#4326).
        let (backend, _) = self.pass_backend(covariance)?;
        let expected_response_var = self.integrated_response_variance(input, &backend)?;
        family_observation_band_per_row(
            response,
            &mean,
            complement.as_ref(),
            &mean_variance,
            &expected_response_var,
            &dispersion,
            z_lower,
            z_upper,
        )
    }
}

impl PredictableModel for DispersionLocationScalePredictor {
    fn predict_plugin_response(
        &self,
        input: &PredictInput,
    ) -> Result<PredictResult, EstimationError> {
        let eta = self.eta_mean(input);
        let mean = self.strategy().inverse_link_array(eta.view())?;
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
        self.noise_sd(input).map(Some)
    }

    fn dispersion_channel(&self) -> Option<&dyn PerRowDispersionChannel> {
        Some(self)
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

impl PerRowDispersionChannel for DispersionLocationScalePredictor {
    fn per_row_dispersion(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        // Per-row precision `exp(eta_d(x))` mapped into the generative
        // NoiseModel's dispersion units (#1125): NB θ, Gamma shape and Beta φ
        // ARE the precision; Tweedie φ is its reciprocal.
        let precision = self.precision(input)?;
        let dispersion = match self.likelihood.response {
            ResponseFamily::Tweedie { .. } => precision.mapv(|pr| 1.0 / pr.max(f64::MIN_POSITIVE)),
            _ => precision,
        };
        Ok(dispersion)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::StandardLink;
    use ndarray::array;

    /// Build a predictor for the given family with unit (intercept-only) design.
    fn make_pred(family: ResponseFamily, link: StandardLink) -> DispersionLocationScalePredictor {
        DispersionLocationScalePredictor {
            beta_mu: array![0.0_f64],
            beta_noise: array![0.0_f64],
            likelihood: LikelihoodSpec::new(family, InverseLink::Standard(link)),
            inverse_link: None,
            covariance: None,
        }
    }

    /// Intercept-only input: noise eta determined by `eta_d_offset` alone
    /// (beta_noise = 0, so eta_d = 0*1 + eta_d_offset = eta_d_offset).
    fn make_input(eta_d_offset: f64) -> PredictInput {
        PredictInput {
            design: DesignMatrix::from(array![[1.0_f64]]),
            offset: array![0.0_f64],
            design_noise: Some(DesignMatrix::from(array![[1.0_f64]])),
            offset_noise: Some(array![eta_d_offset]),
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        }
    }

    /// NegativeBinomial noise SD: `sqrt(mu + mu²/theta)`, theta = precision.
    #[test]
    fn nb_noise_sd_uses_correct_mean_variance_law() {
        let theta = 4.0_f64;
        let mu = 2.0_f64; // exp(ln 2) via log link
        let mut pred = make_pred(
            ResponseFamily::NegativeBinomial {
                theta: 1.0,
                theta_fixed: false,
            },
            StandardLink::Log,
        );
        pred.beta_mu = array![mu.ln()];
        let input = make_input(theta.ln());
        let sd = pred.noise_sd(&input).expect("NB noise_sd");
        let expected = (mu + mu * mu / theta).sqrt();
        assert!(
            (sd[0] - expected).abs() < 1e-12,
            "NB noise_sd: got {:.6e}, expected {:.6e}",
            sd[0],
            expected
        );
    }

    /// Gamma noise SD: `sqrt(mu²/nu)`, nu = precision.
    #[test]
    fn gamma_noise_sd_uses_correct_mean_variance_law() {
        let nu = 5.0_f64;
        let mu = 3.0_f64;
        let mut pred = make_pred(ResponseFamily::Gamma, StandardLink::Log);
        pred.beta_mu = array![mu.ln()];
        let input = make_input(nu.ln());
        let sd = pred.noise_sd(&input).expect("Gamma noise_sd");
        let expected = (mu * mu / nu).sqrt();
        assert!(
            (sd[0] - expected).abs() < 1e-12,
            "Gamma noise_sd: got {:.6e}, expected {:.6e}",
            sd[0],
            expected
        );
    }

    /// Beta noise SD: `sqrt(mu(1-mu)/(1+phi))`, phi = precision; logit link → mu = 0.5 at eta=0.
    #[test]
    fn beta_noise_sd_uses_correct_mean_variance_law() {
        let phi = 7.0_f64;
        let mu = 0.5_f64; // logit⁻¹(0) = 0.5
        let pred = make_pred(ResponseFamily::Beta { phi: 1.0 }, StandardLink::Logit);
        let input = make_input(phi.ln());
        let sd = pred.noise_sd(&input).expect("Beta noise_sd");
        let expected = (mu * (1.0 - mu) / (1.0 + phi)).sqrt();
        assert!(
            (sd[0] - expected).abs() < 1e-12,
            "Beta noise_sd: got {:.6e}, expected {:.6e}",
            sd[0],
            expected
        );
    }

    /// Tweedie noise SD: `sqrt(phi * mu^p)`, phi = 1/precision (precision = exp(eta_d)).
    #[test]
    fn tweedie_noise_sd_uses_reciprocal_precision() {
        let p = 1.5_f64;
        let precision = 4.0_f64;
        let phi = 1.0 / precision;
        let mu = 2.0_f64;
        let mut pred = make_pred(ResponseFamily::Tweedie { p }, StandardLink::Log);
        pred.beta_mu = array![mu.ln()];
        let input = make_input(precision.ln());
        let sd = pred.noise_sd(&input).expect("Tweedie noise_sd");
        let expected = (phi * mu.powf(p)).sqrt();
        assert!(
            (sd[0] - expected).abs() < 1e-12,
            "Tweedie noise_sd: got {:.6e}, expected {:.6e}",
            sd[0],
            expected
        );
    }

    /// Tweedie per_row_dispersion returns `phi = 1/precision`, not precision.
    #[test]
    fn tweedie_per_row_dispersion_is_reciprocal_precision() {
        let precision = 8.0_f64;
        let phi = 1.0 / precision;
        let pred = make_pred(ResponseFamily::Tweedie { p: 1.5 }, StandardLink::Log);
        let input = make_input(precision.ln());
        let disp = pred
            .per_row_dispersion(&input)
            .expect("Tweedie per_row_dispersion");
        assert!(
            (disp[0] - phi).abs() < 1e-12,
            "Tweedie dispersion: got {:.6e}, expected phi={:.6e}",
            disp[0],
            phi
        );
    }

    /// NB per_row_dispersion returns precision (theta) directly, not its reciprocal.
    #[test]
    fn nb_per_row_dispersion_is_precision() {
        let theta = 6.0_f64;
        let pred = make_pred(
            ResponseFamily::NegativeBinomial {
                theta: 1.0,
                theta_fixed: false,
            },
            StandardLink::Log,
        );
        let input = make_input(theta.ln());
        let disp = pred
            .per_row_dispersion(&input)
            .expect("NB per_row_dispersion");
        assert!(
            (disp[0] - theta).abs() < 1e-12,
            "NB dispersion: got {:.6e}, expected theta={:.6e}",
            disp[0],
            theta
        );
    }

    /// A response outside the four dispersion location-scale families has no
    /// mean–variance law here: the noise scale refuses it instead of reporting
    /// an invented `1/precision` variance.
    #[test]
    fn noise_sd_refuses_a_non_dispersion_family() {
        let pred = make_pred(ResponseFamily::Gaussian, StandardLink::Identity);
        let input = make_input(2.0_f64.ln());
        let err = pred
            .noise_sd(&input)
            .expect_err("a Gaussian response has no dispersion location-scale law");
        assert!(
            err.to_string()
                .contains("is not a dispersion location-scale family"),
            "unexpected error: {err}"
        );
    }

    /// Missing noise design matrix returns an error rather than silently using zeros.
    #[test]
    fn precision_errors_without_noise_design() {
        let pred = make_pred(ResponseFamily::Gamma, StandardLink::Log);
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0_f64]]),
            offset: array![0.0_f64],
            design_noise: None, // <-- absent
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        assert!(
            pred.noise_sd(&input).is_err(),
            "noise_sd must error when design_noise is absent"
        );
    }

    /// The integrated observation noise needs the joint (η_μ, η_d) posterior: a
    /// model without coefficient covariance is refused rather than read as a
    /// zero-variance posterior (which would silently report the plug-in law).
    #[test]
    fn observation_noise_integrates_the_supplied_posterior() {
        // A degenerate (zero) posterior is still an explicit posterior, and the
        // integral over it is exactly the plug-in Gamma law `μ²/ν` at μ = 1.
        // That is the positive control for the integral itself; the refusal of a
        // pass that has NO posterior to supply now lives one level up, in
        // `PassCovariance::backend` / `require_posterior_mean_backend`, and is
        // asserted there
        // (`posterior_mean_backend_mismatch_is_a_typed_error_not_a_plugin_fallback`).
        let nu = 5.0_f64;
        let pred = make_pred(ResponseFamily::Gamma, StandardLink::Log);
        let input = make_input(nu.ln());
        let degenerate = Array2::<f64>::zeros((2, 2));
        let backend = PredictionCovarianceBackend::from_dense(degenerate.view());
        let noise = pred
            .integrated_response_variance(&input, &backend)
            .expect("observation noise over an explicit posterior")
            .mapv(f64::sqrt);
        let expected = (1.0 / nu).sqrt();
        assert!(
            (noise[0] - expected).abs() < 1e-12,
            "Gamma observation noise: got {:.6e}, expected {:.6e}",
            noise[0],
            expected
        );
    }
}
