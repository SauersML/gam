//! The posterior of a saved survival marginal-slope fit at its smoothing parameters.

use super::alo_replay::saved_family_of_model;
use super::*;
use crate::inference::model::FittedModel;
use crate::saved_prior::SavedPrior;
use crate::survival::predict::{FittedSurvivalBlocks, FittedSurvivalRows};

/// The log posterior in the saved coefficients: those of the time transform, of the marginal
/// index, of the slope, of the score warp and of the link deviation, in this order. The law of the
/// score is the one the fit used.
pub struct SurvivalMarginalSlopePosterior {
    family: SurvivalMarginalSlopeFamily,
    at_fit: Vec<ParameterBlockState>,
    /// Design and offset of the time block at the exit, of the marginal index and of the slope.
    indices: [(DesignMatrix, Array1<f64>); 3],
    prior: SavedPrior,
}

impl SurvivalMarginalSlopePosterior {
    /// `events` is one where the event was seen and zero where the row is censored.
    pub fn of_saved(
        model: &FittedModel,
        rows: FittedSurvivalRows,
        events: &Array1<f64>,
        prior_weights: &Array1<f64>,
    ) -> Result<Self, String> {
        let FittedSurvivalBlocks::MarginalSlope(blocks) = rows.blocks else {
            return Err("these are the rows of another survival likelihood".to_string());
        };
        let (family, at_fit) =
            saved_family_of_model(model, &blocks, &rows.entry_at_origin, events, prior_weights)?;
        let fit = model.unified().ok_or("a marginal-slope posterior needs the saved fit")?;
        let posterior = Self {
            family,
            at_fit,
            indices: [
                (blocks.time.exit, blocks.time.exit_offset),
                (blocks.marginal, blocks.marginal_offset),
                (blocks.slope, blocks.slope_offset),
            ],
            prior: SavedPrior::of_fit(fit)?,
        };
        // A sampler only learns that a point has no density. Why the fitted one has none is said
        // here.
        posterior
            .log_likelihood(&fit.beta)
            .map_err(|error| format!("the likelihood at the fitted coefficients: {error}"))?;
        Ok(posterior)
    }

    /// The log density at `beta` up to a constant, with its gradient. `None` where there is none.
    pub fn log_density(&self, beta: &Array1<f64>, gradient: &mut Array1<f64>) -> Option<f64> {
        let likelihood = self.log_likelihood(beta).ok()?;
        self.prior.log_posterior(beta, likelihood, gradient)
    }

    fn log_likelihood(&self, beta: &Array1<f64>) -> Result<(f64, Array1<f64>), String> {
        let mut blocks = self.at_fit.clone();
        let mut start = 0;
        for block in &mut blocks {
            let end = start + block.beta.len();
            block.beta.assign(&beta.slice(ndarray::s![start..end]));
            start = end;
        }
        for (block, (design, offset)) in blocks.iter_mut().zip(&self.indices) {
            block.eta = design.dot(&block.beta) + offset;
        }
        let ExactNewtonJointGradientEvaluation { log_likelihood, gradient } =
            self.family.joint_gradient(&blocks)?;
        Ok((log_likelihood, gradient))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_orchestration::{FitConfig, fit_formula_to_payload};
    use crate::probability::standard_normal_quantile;
    use crate::saved_prior::assert_posterior_of_fit;
    use crate::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, fitted_survival_rows,
    };

    /// Rows that enter late, are censored, weigh differently and carry offsets: for a normal
    /// score, for one whose law the fit takes from the data, for a slope that changes along
    /// follow-up, and with a warp of the score and a deviation of the link.
    #[test]
    fn saved_survival_marginal_slope_posterior_has_the_slope_and_curvature_of_the_fit() {
        for (formula, slope_formula, skewed, slope_time_k) in [
            ("Surv(entry, exit, event) ~ x", "x", false, None),
            ("Surv(entry, exit, event) ~ x", "1", true, None),
            ("Surv(entry, exit, event) ~ x", "1", false, Some(4)),
            (
                "Surv(entry, exit, event) ~ x + linkwiggle(internal_knots=2)",
                "1 + linkwiggle(internal_knots=2)",
                false,
                None,
            ),
        ] {
            let name = format!("{formula}, slope {slope_formula} over {slope_time_k:?}, {skewed}");
            let rows = (0..400).map(|i| {
                let at = f64::from(i);
                let uniform = |step: f64| (0.5 + step * at).fract();
                let normal = |step: f64| {
                    standard_normal_quantile(uniform(step)).expect("a probability inside (0, 1)")
                };
                let x = -1.0 + at / 200.0;
                let score = normal(0.618_033_988_75);
                let z = if skewed { (0.8 * score).exp() } else { score };
                let [offset, slope_offset] = [0.2 * f64::from(i % 3), 0.1 * f64::from(i % 2)];
                let index = 0.4 * x + offset + (0.4 + slope_offset) * score;
                let failure = (1.1 - index - normal(0.754_877_666_25)).exp();
                let window = 1.0 + 9.0 * uniform(0.569_840_290_99);
                let exit = failure.min(window).max(1e-3);
                let entry = if i % 4 == 0 { 0.3 * exit } else { 0.0 };
                let event = f64::from(u8::from(failure <= window));
                [entry, exit, event, x, z, f64::from(1 + i % 2), offset, slope_offset]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            });
            let headers = ["entry", "exit", "event", "x", "z", "w", "o", "os"];
            let data = gam_data::encode_recordswith_inferred_schema(
                headers.map(str::to_string).to_vec(),
                rows.collect(),
            )
            .expect("encoded rows");
            let config = FitConfig {
                survival_likelihood: Some("marginal-slope".to_string()),
                z_column: Some("z".to_string()),
                slope_formula: Some(slope_formula.to_string()),
                slope_time_k,
                time_num_internal_knots: 3,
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
            let rows = fitted_survival_rows(&SurvivalPredictRequest {
                model: &model,
                data: data.values.view(),
                col_map: &columns,
                training_headers: model.training_headers.as_ref(),
                primary_offset: &column("o"),
                noise_offset: &column("os"),
                time_grid: None,
                with_uncertainty: false,
                estimand: SurvivalPredictEstimand::Plugin,
            })
            .expect("the rows of the fit");
            let posterior = SurvivalMarginalSlopePosterior::of_saved(
                &model,
                rows,
                &column("event"),
                &column("w"),
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let fit = model.unified().expect("a saved fit");
            assert_posterior_of_fit(&name, fit, |beta, gradient| {
                posterior.log_density(beta, gradient)
            });
        }
    }
}
