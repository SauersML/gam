//! The posterior of a saved Bernoulli marginal-slope fit at its smoothing parameters.

use super::family::{BernoulliMarginalSlopeFamily, new_intercept_warm_start_cache_on_law};
use crate::custom_family::ExactNewtonJointGradientEvaluation;
use crate::inference::predict_io::{BernoulliMarginalSlopePredictor, PredictInput};
use crate::model_types::UnifiedFitResult;
use crate::saved_prior::SavedPrior;
use gam_custom_family::FittedJeffreysPrior;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::{EstimationError, ParameterBlockState};
use ndarray::{Array1, Array2, s};

/// The log posterior in the saved coefficients: those of the marginal index, of the slope, of the
/// residual columns, of the score warp and of the link deviation, in this order. The law of the
/// score is the one the fit used.
pub struct BernoulliMarginalSlopePosterior {
    family: BernoulliMarginalSlopeFamily,
    at_fit: Vec<ParameterBlockState>,
    /// What the marginal index and the slope have beside their coefficients.
    offsets: [Array1<f64>; 2],
    jeffreys: FittedJeffreysPrior,
    prior: SavedPrior,
}

impl BernoulliMarginalSlopePredictor {
    /// The posterior of `fit`, which this predictor was made of, on the rows it was fitted to.
    pub fn saved_posterior(
        &self,
        fit: &UnifiedFitResult,
        input: &PredictInput,
        response: &Array1<f64>,
        prior_weights: &Array1<f64>,
    ) -> Result<BernoulliMarginalSlopePosterior, EstimationError> {
        let (family, at_fit) = self.family_at_fit(input, response, prior_weights)?;
        BernoulliMarginalSlopePosterior::of_fit(fit, family, at_fit)
            .map_err(EstimationError::InvalidInput)
    }
}

impl BernoulliMarginalSlopePosterior {
    fn of_fit(
        fit: &UnifiedFitResult,
        mut family: BernoulliMarginalSlopeFamily,
        at_fit: Vec<ParameterBlockState>,
    ) -> Result<Self, String> {
        let width: usize = at_fit.iter().map(|block| block.beta.len()).sum();
        if fit.beta.len() != width {
            return Err(format!(
                "the saved fit has {} coefficients, its rebuilt blocks {width}",
                fit.beta.len()
            ));
        }
        family.jeffreys_armed = fit.artifacts.jeffreys_arming_evidence.is_some();
        let anchors =
            new_intercept_warm_start_cache_on_law(&family.latent_measure, at_fit[0].eta.len())?;
        family.intercept_warm_starts = Some(anchors);
        let beside = |design: &DesignMatrix, block: &ParameterBlockState| {
            &block.eta - &design.dot(&block.beta)
        };
        let offsets = [
            beside(&family.marginal_design, &at_fit[0]),
            beside(&family.slope_design, &at_fit[1]),
        ];
        let mut designs = vec![family.marginal_design.clone(), family.slope_design.clone()];
        // The family reads only the width of these.
        designs.extend(at_fit[2..].iter().map(|block| {
            DesignMatrix::from(Array2::<f64>::zeros((block.eta.len(), block.beta.len())))
        }));
        let jeffreys = FittedJeffreysPrior::of_fit(fit, designs)?;
        let prior = SavedPrior::of_fit(fit)?;
        let posterior = Self { family, at_fit, offsets, jeffreys, prior };
        // A sampler only learns that a point has no density. Why the fitted one has none is said
        // here.
        posterior
            .log_likelihood(&posterior.family, &fit.beta)
            .map_err(|error| format!("the likelihood at the fitted coefficients: {error}"))?
            .ok_or("the Jeffreys prior of the fit is zero at its coefficients")?;
        Ok(posterior)
    }

    /// One chain's log density up to a constant. It writes the gradient, and returns `None` where
    /// there is no density. The chain solves each row's anchor from its own last one. Chains that
    /// shared them would depend on which of them came first.
    pub fn log_density(
        &self,
    ) -> impl FnMut(&Array1<f64>, &mut Array1<f64>) -> Option<f64> + Send + '_ {
        let mut family = self.family.clone();
        family.intercept_warm_starts =
            self.family.intercept_warm_starts.as_ref().map(|anchors| anchors.empty_like());
        move |beta: &Array1<f64>, gradient: &mut Array1<f64>| {
            let likelihood = self.log_likelihood(&family, beta).ok()??;
            self.prior.log_posterior(beta, likelihood, gradient)
        }
    }

    /// With the Jeffreys prior of a fit that armed it. `None` where that prior has no density.
    fn log_likelihood(
        &self,
        family: &BernoulliMarginalSlopeFamily,
        beta: &Array1<f64>,
    ) -> Result<Option<(f64, Array1<f64>)>, String> {
        let mut blocks = self.at_fit.clone();
        let mut start = 0;
        for block in &mut blocks {
            let end = start + block.beta.len();
            block.beta.assign(&beta.slice(s![start..end]));
            start = end;
        }
        blocks[0].eta = family.marginal_design.dot(&blocks[0].beta) + &self.offsets[0];
        blocks[1].eta = family.slope_design.dot(&blocks[1].beta) + &self.offsets[1];
        let ExactNewtonJointGradientEvaluation { log_likelihood, gradient } =
            family.joint_gradient(&blocks)?;
        self.jeffreys
            .add_to(family, &blocks, (log_likelihood, gradient))
            .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use crate::fit_orchestration::{FitConfig, fit_formula_to_payload};
    use crate::inference::model::FittedModel;
    use crate::inference::predict_input::build_predict_input_for_model;
    use crate::probability::{normal_cdf, standard_normal_quantile};
    use crate::saved_prior::assert_posterior_of_fit;

    /// Rows with weights and offsets, for a normal score, for one whose law the fit takes from the
    /// data, with a deviation of the link and a warp of the score, and for a score that decides the
    /// response, where the slope has no finite estimate without the Jeffreys prior.
    #[test]
    fn saved_marginal_slope_posterior_has_the_slope_and_curvature_of_the_fit() {
        for (formula, slope_formula, skewed, decided) in [
            ("y ~ x", "x", false, false),
            ("y ~ x", "1", true, false),
            ("y ~ x + linkwiggle()", "1 + linkwiggle()", false, false),
            ("y ~ x", "1", false, true),
        ] {
            let name =
                format!("{formula}, slope {slope_formula}, skewed {skewed}, decided {decided}");
            let rows = (0..600).map(|i| {
                let at = f64::from(i);
                let uniform = |step: f64| (0.5 + step * at).fract();
                let x = -1.0 + at / 300.0;
                let score = standard_normal_quantile(uniform(0.618_033_988_75))
                    .expect("a probability inside (0, 1)");
                let z = if skewed { (0.8 * score).exp() } else { score };
                let slope_offset = 0.1 * f64::from(i % 2);
                let offset = if decided { -x } else { 0.2 * f64::from(i % 3) };
                let index = -0.3 + 0.5 * x + offset + (0.4 + slope_offset) * score;
                let y = f64::from(u8::from(if decided {
                    score > x
                } else {
                    uniform(0.754_877_666_25) < normal_cdf(index)
                }));
                [y, x, z, f64::from(1 + i % 2), offset, slope_offset]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            });
            let headers = ["y", "x", "z", "w", "o", "os"];
            let data = gam_data::encode_recordswith_inferred_schema(
                headers.map(str::to_string).to_vec(),
                rows.collect(),
            )
            .expect("encoded rows");
            let config = FitConfig {
                family: Some("bernoulli-marginal-slope".to_string()),
                slope_formula: Some(slope_formula.to_string()),
                z_column: Some("z".to_string()),
                weight_column: Some("w".to_string()),
                offset_column: Some("o".to_string()),
                noise_offset_column: Some("os".to_string()),
                ..FitConfig::default()
            };
            let payload = fit_formula_to_payload(formula.to_string(), &data, &config)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let model = FittedModel::from_payload(payload);
            let columns = data.column_map();
            let column = |name: &str| data.values.column(columns[name]).to_owned();
            let input = build_predict_input_for_model(
                &model,
                data.values.view(),
                &columns,
                model.training_headers.as_ref(),
                &column("o"),
                &column("os"),
                true,
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let fit = model.unified().expect("a saved fit");
            let armed = fit.artifacts.jeffreys_arming_evidence.is_some();
            assert_eq!(armed, decided, "{name}: the armed prior");
            let posterior = model
                .bernoulli_marginal_slope_predictor()
                .expect("the predictor of the fit")
                .saved_posterior(fit, &input, &column("y"), &column("w"))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_posterior_of_fit(&name, fit, |beta, gradient| {
                posterior.log_density()(beta, gradient)
            });
        }
    }
}
