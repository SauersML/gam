//! The posterior of a saved location-scale survival fit at its smoothing parameters.

use super::*;
use crate::inference::model::FittedModel;
use crate::saved_prior::SavedPrior;
use crate::survival::construction::{
    SurvivalLikelihoodMode, survival_derivative_guard_for_likelihood,
};
use crate::survival::predict::{FittedSurvivalBlocks, FittedSurvivalRows, LocationScaleRows};
use gam_custom_family::FittedJeffreysPrior;
use gam_linalg::utils::stack_offsets;

/// The log posterior in the saved coefficients: those of the time transform, of the location, of
/// the log scale and of the link wiggle, in this order.
pub struct SurvivalLocationScalePosterior {
    family: SurvivalLocationScaleFamily,
    /// The channels of the first three blocks, in the order in which the family stacks them.
    channels: [[(DesignMatrix, Array1<f64>); 3]; 3],
    jeffreys: FittedJeffreysPrior,
    prior: SavedPrior,
}

impl SurvivalLocationScalePosterior {
    /// `events` is one where the event was seen and zero where the row is censored.
    pub fn of_saved(
        model: &FittedModel,
        rows: FittedSurvivalRows,
        events: Array1<f64>,
        prior_weights: Array1<f64>,
    ) -> Result<Self, String> {
        let entry_active = rows.entry_at_origin.iter().map(|&origin| !origin).collect();
        let FittedSurvivalBlocks::LocationScale(rows) = rows.blocks else {
            return Err("these are the rows of another survival likelihood".to_string());
        };
        let LocationScaleRows { time, location, log_scale } = rows;
        let fit = model
            .unified()
            .ok_or("a location-scale posterior needs the saved fit")?;
        let runtime = model
            .saved_prediction_runtime()
            .map_err(|error| error.to_string())?;
        let inverse_link = runtime
            .inverse_link
            .ok_or("the saved location-scale model has no inverse link")?;

        let dense = |design: &DesignMatrix| design.try_to_dense_arc("saved time transform");
        let [x_time_entry, x_time_exit, x_time_deriv] =
            [dense(&time.entry)?, dense(&time.exit)?, dense(&time.exit_rate)?];
        let warp = runtime.link_wiggle;
        let n = events.len();

        let family = SurvivalLocationScaleFamily {
            n,
            y: events,
            w: prior_weights,
            inverse_link,
            derivative_guard: survival_derivative_guard_for_likelihood(
                SurvivalLikelihoodMode::LocationScale,
            ),
            x_time_entry,
            x_time_exit,
            x_time_deriv,
            time_wiggle_knots: None,
            time_wiggle_degree: None,
            time_wiggle_ncols: 0,
            time_linear_constraints: None,
            x_threshold: location.exit.clone(),
            x_threshold_entry: Some(location.entry.clone()),
            x_threshold_deriv: Some(location.exit_rate.clone()),
            x_log_sigma: log_scale.exit.clone(),
            x_log_sigma_entry: Some(log_scale.entry.clone()),
            x_log_sigma_deriv: Some(log_scale.exit_rate.clone()),
            // The rows evaluate the wiggle at their own index. The family reads its width here.
            x_link_wiggle: warp
                .as_ref()
                .map(|warp| DesignMatrix::from(Array2::<f64>::zeros((n, warp.beta.len())))),
            wiggle_knots: warp.as_ref().map(|warp| Array1::from(warp.knots.clone())),
            wiggle_degree: warp.as_ref().map(|warp| warp.degree),
            // A fit without a time transform has `-log t` in the offsets of its location.
            location_log_time: None,
            entry_active,
            jeffreys_armed: fit.artifacts.jeffreys_arming_evidence.is_some(),
            baseline_theta_tangents: None,
        };
        let mut blocks = vec![time.exit.clone(), location.exit.clone(), log_scale.exit.clone()];
        blocks.extend(family.x_link_wiggle.clone());
        let posterior = Self {
            jeffreys: FittedJeffreysPrior::of_fit(fit, blocks)?,
            family,
            channels: [
                [
                    (time.entry, time.entry_offset),
                    (time.exit, time.exit_offset),
                    (time.exit_rate, time.exit_rate_offset),
                ],
                [
                    (location.exit, location.exit_offset),
                    (location.entry, location.entry_offset),
                    (location.exit_rate, location.exit_rate_offset),
                ],
                [
                    (log_scale.exit, log_scale.exit_offset),
                    (log_scale.entry, log_scale.entry_offset),
                    (log_scale.exit_rate, log_scale.exit_rate_offset),
                ],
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
        let likelihood = self.log_likelihood(beta).ok()??;
        self.prior.log_posterior(beta, likelihood, gradient)
    }

    /// With the Jeffreys prior of a fit that armed it. `None` where that one has no density.
    fn log_likelihood(
        &self,
        beta: &Array1<f64>,
    ) -> Result<Option<(f64, Array1<f64>)>, String> {
        let widths = self.family.joint_block_dims();
        if beta.len() != widths.iter().sum::<usize>() {
            return Err(format!("{} coefficients for blocks of {widths:?}", beta.len()));
        }
        let mut start = 0;
        let mut own = |width: usize| {
            start += width;
            beta.slice(s![start - width..start]).to_owned()
        };
        let mut states: Vec<ParameterBlockState> = self
            .channels
            .iter()
            .zip(&widths)
            .map(|(channels, &width)| {
                let beta = own(width);
                let stack = channels
                    .each_ref()
                    .map(|(design, offset)| design.dot(&beta) + offset);
                ParameterBlockState { eta: stack_offsets(&stack.each_ref()), beta }
            })
            .collect();
        if let Some(&width) = widths.get(self.channels.len()) {
            states.push(ParameterBlockState {
                beta: own(width),
                eta: Array1::zeros(self.family.n),
            });
        }
        self.jeffreys
            .add_to(&self.family, &states, self.family.log_likelihood_and_gradient(&states)?)
            .map_err(|error| error.to_string())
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

    /// Rows that enter late, are censored, weigh differently and carry offsets, for each kind of
    /// block that a fit can have. In the last fit the group `g` has no events, which arms its
    /// Jeffreys prior.
    #[test]
    fn saved_survival_location_scale_posterior_has_the_slope_and_curvature_of_the_fit() {
        for (terms, noise_formula, threshold_time_k, sigma_time_k) in [
            ("x", "1", None, None),
            ("s(x)", "x", None, None),
            ("s(x) + linkwiggle(internal_knots=3)", "x", None, None),
            ("x", "x", Some(4), None),
            ("x", "1", Some(4), Some(4)),
            ("x + linear(g, double_penalty=false)", "1", None, None),
        ] {
            let without_events = terms.contains("linear(g");
            let formula = format!("Surv(entry, exit, event) ~ {terms}");
            let rows = (0..400).map(|i| {
                let at = f64::from(i);
                let x = -2.0 + at / 100.0;
                let noise = standard_normal_quantile((0.5 + 0.618_033_988_75 * at).fract())
                    .expect("a probability inside (0, 1)");
                let [mean_offset, noise_offset] = [0.2 * f64::from(i % 3), 0.1 * f64::from(i % 2)];
                let latent = 0.8 * (1.5 * x).sin() + mean_offset;
                let failure = (latent + (0.2 * x - 0.7 + noise_offset).exp() * noise).exp();
                let censoring = 0.5 + 4.0 * (0.414_213_562_37 * at).fract();
                let exit = failure.min(censoring);
                let entry = if i % 4 == 0 { 0.3 * exit } else { 0.0 };
                let g = i >= 300;
                let event = f64::from(u8::from(failure <= censoring && !(g && without_events)));
                let weight = f64::from(1 + i % 2);
                [entry, exit, event, x, weight, mean_offset, noise_offset, f64::from(u8::from(g))]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            });
            let headers = ["entry", "exit", "event", "x", "w", "o", "on", "g"];
            let data = gam_data::encode_recordswith_inferred_schema(
                headers.map(str::to_string).to_vec(),
                rows.collect(),
            )
            .expect("encoded rows");
            let config = FitConfig {
                survival_likelihood: Some("location-scale".to_string()),
                survival_distribution: "gaussian".to_string(),
                noise_formula: Some(noise_formula.to_string()),
                threshold_time_k,
                sigma_time_k,
                weight_column: Some("w".to_string()),
                offset_column: Some("o".to_string()),
                noise_offset_column: Some("on".to_string()),
                ..FitConfig::default()
            };
            let payload = fit_formula_to_payload(formula, &data, &config)
                .expect("a location-scale fit");
            let model = FittedModel::from_payload(payload);
            let columns = data.column_map();
            let column = |name: &str| data.values.column(columns[name]).to_owned();
            let rows = fitted_survival_rows(&SurvivalPredictRequest {
                model: &model,
                data: data.values.view(),
                col_map: &columns,
                training_headers: model.training_headers.as_ref(),
                primary_offset: &column("o"),
                noise_offset: &column("on"),
                time_grid: None,
                with_uncertainty: false,
                estimand: SurvivalPredictEstimand::Plugin,
            })
            .expect("the rows of the fit");
            let posterior =
                SurvivalLocationScalePosterior::of_saved(&model, rows, column("event"), column("w"))
                    .expect("its posterior");
            let fit = model.unified().expect("a saved fit");
            let name =
                format!("{terms}, along follow-up: {threshold_time_k:?} and {sigma_time_k:?}");
            let armed = fit.artifacts.jeffreys_arming_evidence.is_some();
            assert_eq!(armed, without_events, "{name}: the armed prior");
            assert_posterior_of_fit(&name, fit, |beta, gradient| {
                posterior.log_density(beta, gradient)
            });
        }
    }
}
