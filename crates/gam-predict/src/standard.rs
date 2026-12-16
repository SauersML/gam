use super::*;
use std::borrow::Cow;

/// Standard (single-block) GAM predictor.
pub(crate) struct StandardPredictor {
    pub beta: Array1<f64>,
    pub family: gam_problem::LikelihoodSpec,
    pub link_kind: Option<InverseLink>,
    pub covariance: Option<Array2<f64>>,
    pub link_wiggle: Option<SavedLinkWiggleRuntime>,
}

impl StandardPredictor {
    /// Build a `StandardPredictor` from a `UnifiedFitResult`, extracting beta
    /// from the first block and covariance from the unified result.
    pub(crate) fn from_unified(
        unified: &UnifiedFitResult,
        family: gam_problem::LikelihoodSpec,
        link_kind: Option<InverseLink>,
        link_wiggle: Option<SavedLinkWiggleRuntime>,
    ) -> Result<Self, String> {
        let expected_linkwiggle = link_wiggle.is_some();
        if !expected_linkwiggle
            && (unified.n_blocks() != 1 || unified.block_by_role(BlockRole::LinkWiggle).is_some())
        {
            return Err(
                "StandardPredictor only supports single-block standard fits without link wiggles"
                    .to_string(),
            );
        }
        let beta = if expected_linkwiggle {
            unified
                .block_by_role(BlockRole::Mean)
                .map(|b| b.beta.clone())
                .ok_or_else(|| {
                    "standard link-wiggle unified fit is missing Mean coefficient block".to_string()
                })?
        } else {
            unified
                .blocks
                .first()
                .map(|b| b.beta.clone())
                .ok_or_else(|| {
                    "standard unified fit is missing its sole coefficient block".to_string()
                })?
        };
        let covariance = unified.covariance_conditional.clone();
        Ok(Self {
            beta,
            family,
            link_kind,
            covariance,
            link_wiggle,
        })
    }
}

impl StandardPredictor {
    /// The design in this predictor's whole coefficient frame, and those
    /// coefficients. With a link wiggle this is [`frozen_warp_design`].
    fn joint_design<'a>(
        &self,
        input: &'a PredictInput,
    ) -> Result<(Cow<'a, DesignMatrix>, Array1<f64>), EstimationError> {
        let Some(runtime) = self.link_wiggle.as_ref() else {
            return Ok((Cow::Borrowed(&input.design), self.beta.clone()));
        };
        let coefficients = self.beta.iter().chain(&runtime.beta).copied().collect();
        Ok((Cow::Owned(frozen_warp_design(runtime, input)?), coefficients))
    }

    /// The point prediction, with standard errors when a covariance `backend`
    /// is given (conditional or smoothing-corrected, at the caller's choice).
    fn state_from_backend(
        &self,
        input: &PredictInput,
        backend: Option<&PredictionCovarianceBackend<'_>>,
    ) -> Result<PredictionWithSE, EstimationError> {
        let (design, coefficients) = self.joint_design(input)?;
        let eta = design.dot(&coefficients) + &input.offset;
        let strategy = strategy_for_family(self.family.clone(), self.link_kind.as_ref());
        // One jet evaluation gives the mean and the slope its delta-method SE needs.
        let (mean, dmu_deta) = inverse_link_mean_and_d1(&strategy, eta.view())?;
        let eta_se = backend
            .map(|backend| eta_standard_errors_from_backend(&design, backend))
            .transpose()?;
        let mean_se = eta_se
            .as_ref()
            .map(|se| delta_method_mean_se_from_d1(&dmu_deta, se));
        Ok(PredictionWithSE {
            eta,
            mean,
            eta_se,
            mean_se,
        })
    }

    /// The link-wiggle posterior-mean state: the per-row mean integrated over
    /// the posterior of η. The wiggle-free path is the richer
    /// [`predict_gam_posterior_mean_from_backend`] engine.
    fn wiggle_posterior_mean_state(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
    ) -> Result<LinearState, EstimationError> {
        let (design, coefficients) = self.joint_design(input)?;
        let backend = require_posterior_mean_backend(
            fit,
            self.covariance.as_ref(),
            coefficients.len(),
            "standard link-wiggle posterior mean",
        )?;
        let eta = design.dot(&coefficients) + &input.offset;
        let eta_se = eta_standard_errors_from_backend(&design, &backend)?;
        let strategy = strategy_for_family(self.family.clone(), self.link_kind.as_ref());
        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        // `E[g⁻¹(η)]` can genuinely overflow f64 on a degenerate fit (se in the
        // thousands); +inf is then the correctly rounded value of the integral
        // and is reported as such, like the wiggle-free engine does.
        let mean = eta
            .iter()
            .zip(eta_se.iter())
            .map(|(&e, &se)| strategy.posterior_mean(&quadctx, e, se))
            .collect::<Result<Array1<f64>, _>>()?;
        // The posterior SD `√Var[g⁻¹(η)]`: the delta-method `|dμ/dη̂|·SE(η)`
        // collapses to zero where the inverse link saturates although the
        // posterior of μ stays wide.
        let mean_se = self.posterior_response_sd(&eta, &eta_se)?;
        Ok(LinearState {
            score_derivative: None,
            eta,
            mean,
            eta_se: Some(eta_se),
            mean_se,
            response_index: None,
            // Posterior-mean integration always uses the conditional posterior.
            covariance_source: InferenceCovarianceMode::Conditional,
        })
    }
}

/// Link-wiggle full-uncertainty / posterior-mean policy for the standard
/// predictor. Only the wiggle path routes through the generic drivers; the
/// wiggle-free path keeps the richer [`predict_gamwith_uncertainty`] /
/// `predict_gam_posterior_mean_from_backend` engines (extrapolation variance,
/// smoothing-corrected backend selection), which are
/// the canonical standard engines, not duplicated boilerplate.
impl PredictionTransform for StandardPredictor {
    fn point_state(&self, input: &PredictInput) -> Result<LinearState, EstimationError> {
        let with_se = self.predict_with_uncertainty(input)?;
        Ok(LinearState {
            score_derivative: None,
            eta: with_se.eta,
            mean: with_se.mean,
            eta_se: with_se.eta_se,
            mean_se: with_se.mean_se,
            response_index: None,
            // Point state is built from the predictor's stored conditional
            // covariance.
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
        match pass {
            PredictPass::FullUncertainty => {
                // Build the SE backend from the requested covariance mode
                // (conditional vs. smoothing-corrected) rather than the
                // predictor's stored conditional covariance, so a caller asking
                // for corrected/full intervals gets the wider SEs and the
                // provenance flag is honest. Only the link-wiggle path reaches
                // here; the wiggle-free path is served by the dedicated
                // `predict_gamwith_uncertainty` engine, which already threads the
                // mode through `select_uncertainty_backend`.
                let p_total = self.beta.len()
                    + self.link_wiggle.as_ref().map_or(0, |runtime| runtime.beta.len());
                let (backend, covariance_source) = fit.select_uncertainty_backend(
                    p_total,
                    covariance_mode,
                    "standard link-wiggle",
                )?;
                let state = self.state_from_backend(input, Some(&backend))?;
                Ok(LinearState {
                    score_derivative: None,
                    eta: state.eta,
                    mean: state.mean,
                    eta_se: state.eta_se,
                    mean_se: state.mean_se,
                    response_index: None,
                    covariance_source,
                })
            }
            PredictPass::PosteriorMean => self.wiggle_posterior_mean_state(input, fit),
        }
    }

    fn response(&self, eta: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        let strategy = strategy_for_family(self.family.clone(), self.link_kind.as_ref());
        strategy.inverse_link_array(eta.view())
    }

    fn response_jacobian_rows(&self) -> Result<ResponseInterval, EstimationError> {
        // Both passes report the image of the wiggled-η interval
        // `η ± z·SE(η)` under the monotone inverse link. The wiggle is already
        // inside η, so the band lies inside the link's range by construction; a
        // delta band `μ ± z·|dμ/dη|·SE(η)` leaves `[0, 1]` where the link saturates.
        // Half-line links (sqrt/inverse/identity on a positive family) cut
        // the η interval at the feasible boundary before mapping it.
        let spec = spec_from_family_link(self.family.clone(), self.link_kind.as_ref());
        Ok(ResponseInterval::TransformEta(EtaDomain::of_spec(&spec)?))
    }

    fn bounds(&self) -> ResponseBounds {
        let spec = spec_from_family_link(self.family.clone(), self.link_kind.as_ref());
        ResponseBounds::for_family(&spec.response)
    }

    fn response_family(&self) -> ResponseFamily {
        self.family.response.clone()
    }

    fn posterior_response_sd(
        &self,
        eta: &Array1<f64>,
        eta_se: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        let strategy = strategy_for_family(self.family.clone(), self.link_kind.as_ref());
        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        eta.iter()
            .zip(eta_se.iter())
            .map(|(&e, &se)| {
                strategy
                    .posterior_meanvariance(&quadctx, e, se)
                    .map(|(_, var)| var.sqrt())
            })
            .collect::<Result<Array1<f64>, _>>()
            .map(Some)
    }
}

impl PredictableModel for StandardPredictor {
    fn predict_plugin_response(
        &self,
        input: &PredictInput,
    ) -> Result<PredictResult, EstimationError> {
        let (design, coefficients) = self.joint_design(input)?;
        let eta = design.dot(&coefficients) + &input.offset;
        let strategy = strategy_for_family(self.family.clone(), self.link_kind.as_ref());
        let mean = strategy.inverse_link_array(eta.view())?;
        Ok(PredictResult { eta, mean })
    }

    fn predict_with_uncertainty(
        &self,
        input: &PredictInput,
    ) -> Result<PredictionWithSE, EstimationError> {
        let backend = self
            .covariance
            .as_ref()
            .map(|covariance| PredictionCovarianceBackend::from_dense(covariance.view()));
        self.state_from_backend(input, backend.as_ref())
    }

    fn predict_full_uncertainty(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
        options: &PredictUncertaintyOptions,
    ) -> Result<PredictUncertaintyResult, EstimationError> {
        // Wiggle-free standard fits use the richer dedicated engine (bias
        // correction, extrapolation variance, smoothing-corrected backend);
        // the link-wiggle path shares the generic interval driver.
        if self.link_wiggle.is_none() {
            return predict_gamwith_uncertainty(
                input.design.clone(),
                self.beta.view(),
                input.offset.view(),
                spec_from_family_link(self.family.clone(), self.link_kind.as_ref()),
                fit,
                options,
            );
        }
        predict_full_uncertainty_generic(self, input, fit, options)
    }

    fn predict_posterior_mean(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
        options: &PosteriorMeanOptions,
    ) -> Result<PredictPosteriorMeanResult, EstimationError> {
        // Wiggle-free standard fits use the dedicated posterior-mean engine
        // (bias correction via the fit-derived strategy); the link-wiggle path
        // shares the generic posterior-mean driver.
        if self.link_wiggle.is_none() {
            // POINT: the posterior mean `E[g⁻¹(η)]` integrates the *conditional*
            // posterior. This is the single reported point estimate regardless of
            // whether (or how) uncertainty is requested (issue #398), so it is
            // always built from the conditional covariance — never the
            // smoothing-widened one. `covariance_mode` only shapes the
            // uncertainty attached below.
            let backend = require_posterior_mean_backend(
                fit,
                self.covariance.as_ref(),
                self.beta.len(),
                "standard posterior mean",
            )?;
            let family = spec_from_family_link(self.family.clone(), self.link_kind.as_ref());
            let strategy = strategy_from_fit(&family, fit)?;
            // The coefficients that `summary()` and the plug-in columns report are the mode of
            // the posterior. Under a curved link its centre lies elsewhere, and the average and
            // its band stand on that.
            let mut center = self.beta.clone();
            if let Some(shift) = fit.posterior_shift()? {
                center += shift;
            }
            let mut result = predict_gam_posterior_mean_from_backend(
                input.design.clone(),
                center.view(),
                input.offset.view(),
                &backend,
                &strategy,
                "standard posterior mean",
            )?;
            result.point_covariance_provenance = PointCovarianceProvenance::of_fit(fit);
            if let Some(level) = options.confidence_level {
                // UNCERTAINTY: the reported SE, credible bounds and observation
                // band honour `covariance_mode`. We borrow the SE / TransformEta
                // mean bounds / mean-scale SE from the shared full-uncertainty
                // engine (which threads the mode through `select_uncertainty_
                // backend` and resolves any fitted adaptive-link state), but keep
                // the posterior-mean point above and re-centre the observation
                // band on it — so the point is unchanged while the bands widen to
                // include smoothing-parameter uncertainty exactly as for the
                // non-posterior-mean families. (Issues #811/#812: this dispatch
                // arm previously ignored both `observation_interval` and
                // `covariance_mode`.)
                let unc_options = PredictUncertaintyOptions {
                    confidence_level: level,
                    covariance_mode: options.covariance_mode,
                    // The engine builds the observation band from the posterior
                    // moments of μ under the requested covariance's η law (#3140),
                    // so it is adopted as it comes.
                    includeobservation_interval: options.include_observation_interval,
                    // V∞ §5: the measure-jet extrapolation variance widens the
                    // band adopted below, never the posterior-mean point above.
                    extrapolation_variance: options.extrapolation_variance.clone(),
                    // The adopted band is a weighted Gaussian's `σ̂²/w_i` band
                    // under a curved link too (#2077, #3957).
                    observation_prior_weights: options.observation_prior_weights.clone(),
                    ..PredictUncertaintyOptions::default()
                };
                let unc = predict_gamwith_uncertainty(
                    input.design.clone(),
                    center.view(),
                    input.offset.view(),
                    self.family.clone(),
                    fit,
                    &unc_options,
                )?;
                // Adopt the covariance-mode η-scale SE, then re-derive the
                // TransformEta credible bounds from the posterior-mean point's own
                // η, so the bounds stay centred consistently with the reported
                // point — only their width changes with `covariance_mode`.
                result.eta_standard_error = unc.eta_standard_error;
                // Result-owned provenance (#2296): the SE/band adopted here
                // came from the full-uncertainty engine, so record the exact
                // covariance definition IT resolved — the field the FFI/CLI
                // serialize as `covariance_source`. Leaving this unset made
                // curved-link interval payloads omit the key entirely.
                result.uncertainty_covariance_source = Some(unc.covariance_source);
                let reference = IntervalReference::of_fit(fit)?;
                // The response-scale SE is the posterior SD `√Var[g⁻¹(η)]` the
                // full-uncertainty engine integrated over the same η posterior
                // (including any fitted link-parameter variance), not a
                // delta-method slope at η̂.
                enrich_posterior_mean_bounds(
                    &mut result,
                    level,
                    reference,
                    self.family.clone(),
                    self.link_kind.as_ref(),
                    unc.mean_standard_error.clone(),
                )?;
                result.observation_lower = unc.observation_lower;
                result.observation_upper = unc.observation_upper;
            }
            return Ok(result);
        }
        predict_posterior_mean_generic(self, input, fit, options)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_models::wiggle::monotone_wiggle_basis_with_derivative_order;
    use gam_problem::StandardLink;
    use ndarray::{Array2, array, s};

    fn make_std(beta: Array1<f64>, family: LikelihoodSpec) -> StandardPredictor {
        StandardPredictor {
            beta,
            family,
            link_kind: None,
            covariance: None,
            link_wiggle: None,
        }
    }

    fn simple_input(design: Array2<f64>, offset: Array1<f64>) -> PredictInput {
        PredictInput {
            design: DesignMatrix::from(design),
            offset,
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        }
    }

    /// #2141: a flexible-link fit holds its warp index fixed, and its saved
    /// covariance is the solver's one lifted through `β_saved = β − A·β_w`. So
    /// `Var(η)` is `x·V_β·xᵀ + b⊥·V_w·b⊥ᵀ` with `b⊥ = B(u) − x·A`, and moving the
    /// mean coefficients by `δ` moves `η` by `x·δ`. A warp index that follows
    /// `β_saved` breaks both, the first by the whole aliased variance `A·V_w·Aᵀ`.
    #[test]
    fn frozen_warp_uncertainty_is_that_of_the_fitted_model() {
        let knots = array![-2.0, -2.0, -2.0, -2.0, -0.7, 0.3, 1.1, 2.0, 2.0, 2.0, 2.0];
        let width = monotone_wiggle_basis_with_derivative_order(array![0.0].view(), &knots, 3, 0)
            .expect("warp basis")
            .ncols();
        let source = array![0.2, 0.9];
        let x = Array2::from_shape_fn((7, 2), |(i, j)| [1.0, -1.5 + 0.5 * i as f64][j]);
        let offset = Array1::from_elem(7, 0.1);
        let runtime = SavedLinkWiggleRuntime {
            knots: knots.to_vec(),
            degree: 3,
            penalty_metadata: None,
            beta: vec![0.4; width],
            frozen_index_beta: Some(source.to_vec()),
        };
        let alias = Array2::from_shape_fn((2, width), |(i, j)| [0.5, 0.1 * (j + 1) as f64][i]);
        let index = x.dot(&source) + &offset;
        let residual_warp = runtime.design(&index).expect("warp at the index") - x.dot(&alias);
        let (v_beta, v_warp) = (0.01, 4.0);
        let solver = Array1::from_shape_fn(2 + width, |j| if j < 2 { v_beta } else { v_warp });
        let mut lift = Array2::<f64>::eye(2 + width);
        lift.slice_mut(s![..2, 2..]).assign(&(-&alias));
        let mut predictor = make_std(array![-0.6, 0.3], LikelihoodSpec::gaussian_identity());
        predictor.covariance = Some((&lift * &solver).dot(&lift.t()));
        predictor.link_wiggle = Some(runtime);
        let input = simple_input(x.clone(), offset);

        let state = predictor.predict_with_uncertainty(&input).expect("prediction");
        let se = state.eta_se.expect("standard errors");
        for (row, &se) in se.iter().enumerate() {
            let (x, warp) = (x.row(row), residual_warp.row(row));
            let expected = (v_beta * x.dot(&x) + v_warp * warp.dot(&warp)).sqrt();
            assert!((se - expected).abs() < 1e-9 * expected, "row {row}: {se} vs {expected}");
        }
        let step = array![1.0, -2.0];
        predictor.beta += &step;
        let moved = predictor.predict_plugin_response(&input).expect("moved").eta;
        for (change, expected) in (moved - &state.eta).iter().zip(&x.dot(&step)) {
            assert!((change - expected).abs() < 1e-12, "{change} vs {expected}");
        }
    }

    /// Gaussian identity link: eta = X @ beta + offset, mean = eta (identity).
    #[test]
    fn gaussian_identity_eta_equals_x_beta() {
        let beta = array![1.0_f64, -0.5, 2.0];
        let pred = make_std(beta.clone(), LikelihoodSpec::gaussian_identity());
        let x = array![[1.0_f64, 0.3, -0.7], [1.0, -0.2, 1.1]];
        let offset = array![0.1_f64, -0.2];
        let input = simple_input(x.clone(), offset.clone());
        let result = pred.predict_plugin_response(&input).expect("plugin");
        let expected_eta = x.dot(&beta) + &offset;
        for i in 0..2 {
            assert!(
                (result.eta[i] - expected_eta[i]).abs() < 1e-12,
                "Gaussian identity eta[{i}]: got {:.6e}, expected {:.6e}",
                result.eta[i],
                expected_eta[i]
            );
            // Identity link: mean == eta
            assert!(
                (result.mean[i] - result.eta[i]).abs() < 1e-12,
                "Gaussian identity mean[{i}] must equal eta"
            );
        }
    }

    /// Poisson log link: mean = exp(X @ beta + offset).
    #[test]
    fn poisson_log_mean_is_exp_eta() {
        let beta = array![0.5_f64, -0.3];
        let pred = make_std(
            beta.clone(),
            LikelihoodSpec::new(
                ResponseFamily::Poisson,
                InverseLink::Standard(StandardLink::Log),
            ),
        );
        let x = array![[1.0_f64, 0.8], [1.0, -0.5]];
        let offset = array![0.0_f64, 0.2];
        let input = simple_input(x.clone(), offset.clone());
        let result = pred.predict_plugin_response(&input).expect("plugin");
        let eta_exp = x.dot(&beta) + &offset;
        for i in 0..2 {
            assert!(
                (result.eta[i] - eta_exp[i]).abs() < 1e-12,
                "Poisson log eta[{i}]"
            );
            assert!(
                (result.mean[i] - eta_exp[i].exp()).abs() < 1e-12,
                "Poisson log mean[{i}]: got {:.6e}, expected {:.6e}",
                result.mean[i],
                eta_exp[i].exp()
            );
        }
    }

    /// Binomial logit link: mean = 1/(1 + exp(-eta)).
    #[test]
    fn binomial_logit_mean_is_sigmoid_eta() {
        let beta = array![0.0_f64]; // eta = 0 → mean = 0.5
        let pred = make_std(
            beta,
            LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Logit),
            ),
        );
        let input = simple_input(array![[1.0_f64]], array![0.0_f64]);
        let result = pred.predict_plugin_response(&input).expect("plugin");
        assert!(
            (result.mean[0] - 0.5).abs() < 1e-12,
            "logit(0) → mean = 0.5, got {}",
            result.mean[0]
        );
    }

    /// Covariance-backed point_state emits eta_se and mean_se;
    /// for identity link eta_se² = x @ Vb @ x.T (diagonal entries).
    #[test]
    fn point_state_with_covariance_emits_ses() {
        let beta = array![1.0_f64, 0.5];
        let cov = array![[0.04_f64, 0.0], [0.0, 0.01]];
        let mut pred = make_std(beta.clone(), LikelihoodSpec::gaussian_identity());
        pred.covariance = Some(cov.clone());
        let x = array![[1.0_f64, 2.0]]; // 1 row
        let offset = array![0.0_f64];
        let input = simple_input(x.clone(), offset);
        let state = pred.point_state(&input).expect("point_state");
        let eta_se = state.eta_se.expect("eta_se must be Some with covariance");
        // delta-method: eta_se² = x @ Vb @ x.T = 0.04 + 4 * 0.01 = 0.08
        let expected_var = 0.04_f64 + 4.0 * 0.01;
        let expected_se = expected_var.sqrt();
        assert!(
            (eta_se[0] - expected_se).abs() < 1e-12,
            "eta_se[0]: got {:.6e}, expected {:.6e}",
            eta_se[0],
            expected_se
        );
        // For Gaussian identity, dmu/deta = 1, so mean_se == eta_se
        let mean_se = state.mean_se.expect("mean_se must be Some with covariance");
        assert!(
            (mean_se[0] - eta_se[0]).abs() < 1e-12,
            "Gaussian identity: mean_se must equal eta_se"
        );
    }

    /// No covariance → point_state returns None for eta_se and mean_se.
    #[test]
    fn point_state_without_covariance_has_no_ses() {
        let pred = make_std(array![0.0_f64], LikelihoodSpec::gaussian_identity());
        let input = simple_input(array![[1.0_f64]], array![0.0_f64]);
        let state = pred.point_state(&input).expect("point_state");
        assert!(
            state.eta_se.is_none(),
            "no covariance → eta_se must be None"
        );
        assert!(
            state.mean_se.is_none(),
            "no covariance → mean_se must be None"
        );
    }
}
