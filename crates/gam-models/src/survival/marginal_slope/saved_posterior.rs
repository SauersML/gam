//! The posterior of a saved survival marginal-slope fit at its smoothing parameters.

use super::alo_replay::saved_family_of_model;
use super::*;
use crate::inference::model::FittedModel;
use crate::saved_prior::SavedPrior;
use crate::survival::predict::{FittedSurvivalBlocks, FittedSurvivalRows};
use gam_custom_family::FittedJeffreysPrior;

/// The log posterior in the saved coefficients: those of the time transform, of the marginal
/// index, of the slope of each score, of the score warp and of the link deviation, in this order.
/// The law of the scores is the one the fit used.
pub struct SurvivalMarginalSlopePosterior {
    family: SurvivalMarginalSlopeFamily,
    at_fit: Vec<ParameterBlockState>,
    /// What the time block at the exit, the marginal index and the slope have beside their
    /// coefficients.
    offsets: [Array1<f64>; 3],
    jeffreys: FittedJeffreysPrior,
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
        let (mut family, at_fit) =
            saved_family_of_model(model, &blocks, &rows.entry_at_origin, events, prior_weights)?;
        let fit = model.unified().ok_or("a marginal-slope posterior needs the saved fit")?;
        family.jeffreys_armed = fit.artifacts.jeffreys_arming_evidence.is_some();
        let designs = Self::designs(&family);
        let offsets = std::array::from_fn(|k| &at_fit[k].eta - &designs[k].dot(&at_fit[k].beta));
        let mut designs = designs.map(DesignMatrix::clone).to_vec();
        // The family reads only the width of these.
        designs.extend(at_fit[3..].iter().map(|block| {
            DesignMatrix::from(Array2::<f64>::zeros((block.eta.len(), block.beta.len())))
        }));
        let jeffreys = FittedJeffreysPrior::of_fit(fit, designs)?;
        let prior = SavedPrior::of_fit(fit)?;
        let posterior = Self { family, at_fit, offsets, jeffreys, prior };
        // A sampler only learns that a point has no density. Why the fitted one has none is said
        // here.
        posterior
            .log_likelihood(&fit.beta)
            .map_err(|error| format!("the likelihood at the fitted coefficients: {error}"))?
            .ok_or("the Jeffreys prior of the fit is zero at its coefficients")?;
        Ok(posterior)
    }

    fn designs(family: &SurvivalMarginalSlopeFamily) -> [&DesignMatrix; 3] {
        [
            &family.design_exit,
            &family.marginal_design,
            family.slope_layout.coefficient_design(),
        ]
    }

    /// The log density at `beta` up to a constant, with its gradient. `None` where there is none.
    pub fn log_density(&self, beta: &Array1<f64>, gradient: &mut Array1<f64>) -> Option<f64> {
        let likelihood = self.log_likelihood(beta).ok()??;
        self.prior.log_posterior(beta, likelihood, gradient)
    }

    /// With the Jeffreys prior of a fit that armed it. `None` where that prior has no density.
    fn log_likelihood(
        &self,
        beta: &Array1<f64>,
    ) -> Result<Option<(f64, Array1<f64>)>, String> {
        let mut blocks = self.at_fit.clone();
        let mut start = 0;
        for block in &mut blocks {
            let end = start + block.beta.len();
            block.beta.assign(&beta.slice(ndarray::s![start..end]));
            start = end;
        }
        let designs = Self::designs(&self.family);
        for ((block, design), offset) in blocks.iter_mut().zip(designs).zip(&self.offsets) {
            block.eta = design.dot(&block.beta) + offset;
        }
        let ExactNewtonJointGradientEvaluation { log_likelihood, gradient } =
            self.family.joint_gradient(&blocks)?;
        self.jeffreys
            .add_to(&self.family, &blocks, (log_likelihood, gradient))
            .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::super::alo_replay::row_program;
    use super::*;
    use crate::fit_orchestration::{FitConfig, fit_formula_to_payload};
    use crate::probability::standard_normal_quantile;
    use crate::saved_prior::assert_posterior_of_fit;
    use crate::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, fitted_survival_rows,
    };

    /// Rows that enter late, are censored, weigh differently and carry offsets: the posterior has the
    /// slope and the curvature of their fit, and the rows leave-one-out reads add up to the gradient
    /// of the likelihood. A formula with `g` has a group without events, whose coefficient has no
    /// finite estimate without the Jeffreys prior.
    fn check(formula: &str, slope_formula: &str, skewed: bool, slope_time_k: Option<usize>) {
        let name = format!("{formula}, slope {slope_formula} over {slope_time_k:?}, {skewed}");
        let without_events = formula.contains("linear(g");
        let rows = (0..400).map(|i| {
            let at = f64::from(i);
            let uniform = |step: f64| (0.5 + step * at).fract();
            let normal = |step: f64| {
                standard_normal_quantile(uniform(step)).expect("a probability inside (0, 1)")
            };
            let x = -1.0 + at / 200.0;
            let score = normal(0.618_033_988_75);
            let z = if skewed { (0.8 * score).exp() } else { score };
            let z2 = 0.6 * score + 0.8 * normal(0.707_106_781_19);
            let [offset, slope_offset] = [0.2 * f64::from(i % 3), 0.1 * f64::from(i % 2)];
            let index = 0.4 * x + offset + (0.4 + slope_offset) * score + 0.2 * z2;
            let failure = (1.1 - index - normal(0.754_877_666_25)).exp();
            let window = 1.0 + 9.0 * uniform(0.569_840_290_99);
            let exit = failure.min(window).max(1e-3);
            let entry = if i % 4 == 0 { 0.3 * exit } else { 0.0 };
            let g = i % 5 == 2;
            let event = f64::from(u8::from(failure <= window && !(g && without_events)));
            let [g, weight] = [f64::from(u8::from(g)), f64::from(1 + i % 2)];
            [entry, exit, event, x, z, z2, weight, offset, slope_offset, g]
                .map(|value| format!("{value:.17e}"))
                .to_vec()
                .into()
        });
        let headers = ["entry", "exit", "event", "x", "z", "z2", "w", "o", "os", "g"];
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
        let armed = fit.artifacts.jeffreys_arming_evidence.is_some();
        assert_eq!(armed, without_events, "{name}: the armed prior");
        assert_posterior_of_fit(&name, fit, |beta, gradient| {
            posterior.log_density(beta, gradient)
        });

        let ExactNewtonJointGradientEvaluation { gradient, .. } =
            posterior.family.joint_gradient(&posterior.at_fit).expect("a likelihood");
        let by_row = row_program(posterior.family.clone(), posterior.at_fit.clone())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut summed = Array1::<f64>::zeros(gradient.len());
        for row in 0..data.values.nrows() {
            summed -= &(by_row.row)(row).expect("a row").nll_score;
        }
        for (rows, joint) in summed.iter().zip(&gradient) {
            approx::assert_relative_eq!(*rows, *joint, epsilon = 1e-7, max_relative = 1e-7);
        }
    }

    #[test]
    fn saved_survival_marginal_slope_posterior_of_a_normal_score() {
        check("Surv(entry, exit, event) ~ x", "x", false, None);
    }

    /// The fit takes the law of the score from the data.
    #[test]
    fn saved_survival_marginal_slope_posterior_of_a_skewed_score() {
        check("Surv(entry, exit, event) ~ x", "1", true, None);
    }

    #[test]
    fn saved_survival_marginal_slope_posterior_of_a_slope_along_follow_up() {
        check("Surv(entry, exit, event) ~ x", "1", false, Some(4));
    }

    #[test]
    fn saved_survival_marginal_slope_posterior_of_a_group_without_events() {
        let formula = "Surv(entry, exit, event) ~ x + linear(g, double_penalty=false)";
        check(formula, "1", false, None);
    }

    #[test]
    fn saved_survival_marginal_slope_posterior_with_a_warp_and_a_link_deviation() {
        let wiggle = "linkwiggle(internal_knots=2)";
        let formula = format!("Surv(entry, exit, event) ~ x + {wiggle}");
        check(&formula, &format!("1 + {wiggle}"), false, None);
    }

    #[test]
    fn saved_survival_marginal_slope_posterior_of_two_normal_scores() {
        check("Surv(entry, exit, event) ~ x", "slope(z, x) + slope(z2, 1)", false, None);
    }

    #[test]
    fn saved_survival_marginal_slope_posterior_of_a_smooth_slope_on_each_score() {
        check("Surv(entry, exit, event) ~ x", "slope(z, s(x)) + slope(z2, s(x))", false, None);
    }

    #[test]
    fn saved_survival_marginal_slope_posterior_of_two_scores_with_an_estimated_law() {
        check("Surv(entry, exit, event) ~ x", "slope(z, x) + slope(z2, 1)", true, None);
    }
}
