//! The posterior of a saved latent survival fit at its smoothing parameters.

use super::*;
use crate::inference::model::FittedModel;
use crate::saved_prior::SavedPrior;
use crate::survival::construction::SurvivalLikelihoodMode;
use crate::survival::predict::{
    EntryExitBlock, FittedSurvivalBlocks, FittedSurvivalRows, LatentWindowRows,
    require_saved_survival_likelihood_mode,
};
use gam_custom_family::FittedJeffreysPrior;
use ndarray::{Axis, concatenate};

enum Family {
    Survival(LatentSurvivalFamily),
    Binary(LatentBinaryFamily),
}

/// The log posterior in the saved coefficients: those of the time transform, of the mean of the
/// frailty and, where the fit learned it, of the log of the frailty's spread, in this order.
pub struct LatentSurvivalPosterior {
    family: Family,
    time: EntryExitBlock,
    mean: DesignMatrix,
    mean_offset: Array1<f64>,
    jeffreys: FittedJeffreysPrior,
    prior: SavedPrior,
}

impl LatentSurvivalPosterior {
    /// `events` is one where the event was seen, in its interval if the rows have intervals, and
    /// zero where the row is censored.
    pub fn of_saved(
        model: &FittedModel,
        rows: FittedSurvivalRows,
        events: Array1<u8>,
        prior_weights: Array1<f64>,
    ) -> Result<Self, String> {
        let entry_at_origin = rows.entry_at_origin;
        let FittedSurvivalBlocks::Latent(rows) = rows.blocks else {
            return Err("these are the rows of another survival likelihood".to_string());
        };
        let LatentWindowRows {
            time,
            right,
            covariates: mean,
            offset: mean_offset,
            unloaded_mass_entry,
            unloaded_mass_exit,
            unloaded_hazard_exit,
        } = rows;
        let fit = model.unified().ok_or("a latent survival posterior needs the saved fit")?;
        let frailty = model.payload().family_state.frailty();
        let frailty = frailty.ok_or("the saved latent survival model has no frailty")?;
        let (latent_sd, hazard_loading) =
            fixed_latent_hazard_frailty(frailty, "a latent survival posterior")?;
        let binary = require_saved_survival_likelihood_mode(model)
            .map_err(|error| error.to_string())?
            == SurvivalLikelihoodMode::LatentBinary;

        let widths = [time.exit.ncols(), mean.ncols()];
        let fixed: usize = widths.iter().sum();
        let learned = !binary && fit.beta.len() == fixed + 1;
        if !learned && fit.beta.len() != fixed {
            return Err(format!(
                "the saved fit has {} coefficients, its rebuilt designs {fixed}",
                fit.beta.len()
            ));
        }

        let n = events.len();
        let dense = |design: &DesignMatrix| design.try_to_dense_arc("saved time transform");
        let [x_time_entry, x_time_exit] = [dense(&time.entry)?, dense(&time.exit)?];
        let jeffreys_armed = fit.artifacts.jeffreys_arming_evidence.is_some();
        let kernels = Arc::new(KernelStore::new(n));
        let family = if binary {
            Family::Binary(LatentBinaryFamily {
                event_target: events,
                weights: prior_weights,
                latent_sd,
                hazard_loading,
                entry_at_origin,
                unloaded_mass_entry,
                unloaded_mass_exit,
                x_time_entry,
                x_time_exit,
                x_mean: mean.clone(),
                time_derivative_guard_rows: None,
                kernels,
                baseline_theta_rows: None,
                jeffreys_armed,
            })
        } else {
            let event_target = match &right {
                Some(_) => events.mapv(|event| match event {
                    1 => LATENT_SURVIVAL_EVENT_INTERVAL,
                    event => event,
                }),
                None => events,
            };
            let (x_time_right, time_offset_right, unloaded_mass_right) = match right {
                Some(right) => (dense(&right.design)?, right.offset, right.unloaded_mass),
                None => (x_time_exit.clone(), Array1::zeros(n), Array1::zeros(n)),
            };
            Family::Survival(LatentSurvivalFamily {
                event_target,
                weights: prior_weights,
                latent_sd_fixed: (!learned).then_some(latent_sd),
                hazard_loading,
                entry_at_origin,
                unloaded_mass_entry,
                unloaded_mass_exit,
                unloaded_hazard_exit,
                x_time_entry,
                x_time_exit,
                x_time_derivative_exit: dense(&time.exit_rate)?,
                x_time_right,
                time_offset_right,
                unloaded_mass_right,
                x_mean: mean.clone(),
                time_derivative_guard_rows: None,
                kernels,
                baseline_theta_rows: None,
                jeffreys_armed,
            })
        };
        let mut blocks = vec![time.exit.clone(), mean.clone()];
        if learned {
            blocks.push(Array2::<f64>::ones((n, 1)).into());
        }
        let jeffreys = FittedJeffreysPrior::of_fit(fit, blocks)?;
        let prior = SavedPrior::of_fit(fit)?;
        let posterior = Self { family, time, mean, mean_offset, jeffreys, prior };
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
        let (time, rest) = beta.view().split_at(Axis(0), self.time.exit.ncols());
        let (mean, log_sd) = rest.split_at(Axis(0), self.mean.ncols());
        let [entry, exit, exit_rate] = self.time.at(time);
        let mean = mean.to_owned();
        let mut states = vec![
            ParameterBlockState {
                beta: time.to_owned(),
                eta: concatenate![Axis(0), entry, exit, exit_rate],
            },
            ParameterBlockState { eta: self.mean.dot(&mean) + &self.mean_offset, beta: mean },
        ];
        if let Some(&log_sd) = log_sd.first() {
            states.push(ParameterBlockState {
                beta: Array1::from_elem(1, log_sd),
                eta: Array1::from_elem(self.mean_offset.len(), log_sd),
            });
        }
        match &self.family {
            Family::Survival(family) => {
                self.jeffreys.add_to(family, &states, family.log_likelihood_and_gradient(&states)?)
            }
            Family::Binary(family) => {
                self.jeffreys.add_to(family, &states, family.log_likelihood_and_gradient(&states)?)
            }
        }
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
    /// latent fit: a given and a learned spread, events seen only within an interval, and a yes or
    /// no at the end of a window. In the last two the group `g` has no events, which arms their
    /// Jeffreys prior.
    #[test]
    fn saved_latent_survival_posterior_has_the_slope_and_curvature_of_the_fit() {
        let given = FrailtyScale::Fixed { sigma: 0.5 };
        let learned = FrailtyScale::Learned { initial_sigma: 0.5 };
        let [follow_up, intervals] =
            ["Surv(entry, exit, event) ~ x", "SurvInterval(left, right, event) ~ x"];
        let grouped = "Surv(entry, exit, event) ~ x + linear(g, double_penalty=false)";
        for (likelihood, formula, scale) in [
            ("latent", follow_up, given),
            ("latent", follow_up, learned),
            ("latent", intervals, given),
            ("latent-binary", follow_up, given),
            ("latent", grouped, given),
            ("latent-binary", grouped, given),
        ] {
            let without_events = formula == grouped;
            let rows = (0..400).map(|i| {
                let at = f64::from(i);
                let uniform = |step: f64| (0.5 + step * at).fract();
                let x = -1.0 + at / 200.0;
                let frailty = 0.5
                    * standard_normal_quantile(uniform(0.618_033_988_75))
                        .expect("a probability inside (0, 1)");
                let offset = 0.2 * f64::from(i % 3);
                let hazard = 0.2 * (0.6 * x + offset + frailty).exp();
                let failure = (-uniform(0.754_877_666_25).ln() / hazard).powf(0.8);
                let window = 1.0 + 9.0 * uniform(0.569_840_290_99);
                let exit = match likelihood {
                    "latent-binary" => window,
                    _ => failure.min(window),
                };
                let entry = if i % 4 == 0 { 0.3 * exit } else { 0.0 };
                let g = i >= 300;
                let event = f64::from(u8::from(failure <= window && !(g && without_events)));
                let left = exit.floor().max(0.25);
                let right = left.floor() + 1.0;
                let [g, weight] = [f64::from(u8::from(g)), f64::from(1 + i % 2)];
                [entry, exit, left, right, event, x, weight, offset, g]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            });
            let headers = ["entry", "exit", "left", "right", "event", "x", "w", "o", "g"];
            let data = gam_data::encode_recordswith_inferred_schema(
                headers.map(str::to_string).to_vec(),
                rows.collect(),
            )
            .expect("encoded rows");
            let config = FitConfig {
                survival_likelihood: Some(likelihood.to_string()),
                baseline_target: "weibull".to_string(),
                frailty: FrailtySpec::HazardMultiplier { scale, loading: HazardLoading::Full },
                weight_column: Some("w".to_string()),
                offset_column: Some("o".to_string()),
                ..FitConfig::default()
            };
            let name = format!("{likelihood}, {formula}, {:?}", config.frailty);
            let payload = fit_formula_to_payload(formula.to_string(), &data, &config)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let model = FittedModel::from_payload(payload);
            let columns = data.column_map();
            let column = |name: &str| data.values.column(columns[name]).to_owned();
            let zeros = Array1::zeros(data.values.nrows());
            let rows = fitted_survival_rows(&SurvivalPredictRequest {
                model: &model,
                data: data.values.view(),
                col_map: &columns,
                training_headers: model.training_headers.as_ref(),
                primary_offset: &column("o"),
                noise_offset: &zeros,
                time_grid: None,
                with_uncertainty: false,
                estimand: SurvivalPredictEstimand::Plugin,
            })
            .expect("the rows of the fit");
            let events = column("event").mapv(|event| u8::from(event == 1.0));
            let posterior = LatentSurvivalPosterior::of_saved(&model, rows, events, column("w"))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let fit = model.unified().expect("a saved fit");
            let armed = fit.artifacts.jeffreys_arming_evidence.is_some();
            assert_eq!(armed, without_events, "{name}: the armed prior");
            assert_posterior_of_fit(&name, fit, |beta, gradient| {
                posterior.log_density(beta, gradient)
            });
        }
    }
}
