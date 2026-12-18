//! The posterior of a saved Royston-Parmar or Weibull fit at its smoothing parameters, in
//! coordinates in which the log exposure of each hazard is linear.
//!
//! The log likelihood of a hazard is `Σ δw·(η + ln η′) − G(β)`, with the exposure
//! `G(β) = Σ w·(e^{η(exit)} − e^{η(entry)})`. The events fix `ln G`. When the rows enter late, `G`
//! falls to zero with the rise of the baseline, and the level takes up what it loses. The
//! posterior then keeps its density up to a rise of zero, along a curve on which the level goes to
//! infinity. The curve bends as the inverse square of the rise. A step that suits the rest of the
//! posterior leaves it at once, and chains that never followed it agree with each other.
//!
//! For a point `v₀` let `r(v) = ln G(v) − ln G(v₀) − ∇ln G(v₀)ᵀ(v − v₀)`, and let the coefficients
//! be `v` with `r(v)` taken off the level. A step of the level is the same step of `ln G`, so `r`
//! does not depend on the level. The map therefore keeps volumes, and
//! `ln G(β) = ln G(v₀) + ∇ln G(v₀)ᵀ(v − v₀)`: the curve is straight. To first order the map is the
//! identity at `v₀`, where a Gaussian reference in `β` serves as it is.

use std::ops::Range;
use std::sync::Arc;

use gam_custom_family::{FittedJeffreysPrior, ParameterBlockState};
use gam_linalg::matrix::DesignMatrix;
use ndarray::{Array1, ArrayViewMut1, s};

use super::{
    CauseSpecificRoystonParmarBlock, CauseSpecificRoystonParmarFamily, FittedSurvivalBlocks,
    FittedSurvivalRows, LogHazardRows, PenaltyBlocks, SurvivalBaselineOffsets,
    SurvivalLikelihoodMode, SurvivalPosteriorWorkspace, SurvivalTimeCovarInputs,
    WorkingModelSurvival, require_saved_survival_likelihood_mode,
    survival_derivative_guard_for_likelihood,
};
use crate::inference::model::FittedModel;
use crate::saved_prior::SavedPrior;

/// The log posterior of the hazards of a fit, one for each type of event. An event of another type
/// is a censored row to a hazard.
pub struct HazardPosterior {
    hazards: Vec<LinearExposure>,
    causes: Vec<Range<usize>>,
    /// The prior of a fit that armed it, with the family whose information it reads.
    jeffreys: Option<(CauseSpecificRoystonParmarFamily, FittedJeffreysPrior)>,
    prior: SavedPrior,
}

impl HazardPosterior {
    /// `events` holds the type of each row's event, counted from one, and zero where the row is
    /// censored.
    pub fn of_saved(
        model: &FittedModel,
        rows: FittedSurvivalRows,
        events: &Array1<u8>,
        prior_weights: &Array1<f64>,
    ) -> Result<Self, String> {
        let FittedSurvivalBlocks::LogHazard(rows) = rows.blocks else {
            return Err("these are the rows of another survival likelihood".to_string());
        };
        let LogHazardRows { causes, time_columns, ages: [age_entry, age_exit], log_hazard } = rows;
        let fit = model.unified().ok_or("a hazard's posterior needs the saved fit")?;
        let mode =
            require_saved_survival_likelihood_mode(model).map_err(|error| error.to_string())?;
        let rising = mode != SurvivalLikelihoodMode::Weibull && time_columns > 0;
        if rising
            && fit.geometry.as_ref().is_none_or(|geometry| geometry.constrained_posterior.is_none())
        {
            return Err(
                "the fit holds its time coefficients at or above zero but saved no posterior cut \
                 there; refit the model"
                    .to_string(),
            );
        }

        let dense = |design: &DesignMatrix| design.try_to_dense_arc("saved log hazard");
        let [entry, exit, exit_rate] =
            [dense(&log_hazard.entry)?, dense(&log_hazard.exit)?, dense(&log_hazard.exit_rate)?];
        let [time, covariates] = [s![.., ..time_columns], s![.., time_columns..]];
        let mut hazard = WorkingModelSurvival::from_time_and_covariates(
            SurvivalTimeCovarInputs {
                age_entry: age_entry.view(),
                age_exit: age_exit.view(),
                event_target: events.mapv(|code| code.min(1)).view(),
                sampleweight: prior_weights.view(),
                time_entry: entry.slice(time).to_owned(),
                time_exit: exit.slice(time).to_owned(),
                time_derivative: exit_rate.slice(time).to_owned(),
                covariates: Arc::new(exit.slice(covariates).to_owned()),
            },
            SurvivalBaselineOffsets {
                eta_entry: log_hazard.entry_offset.view(),
                eta_exit: log_hazard.exit_offset.view(),
                derivative_exit: log_hazard.exit_rate_offset.view(),
            },
            // The saved curvatures give the prior of all hazards at once.
            PenaltyBlocks::new(Vec::new()),
        )
        .map_err(|error| error.to_string())?;
        if rising {
            hazard.set_structural_monotonicity(time_columns).map_err(|error| error.to_string())?;
        }
        let own_events =
            |cause: usize| events.mapv(|code| u8::from(usize::from(code) == cause + 1));
        let level = (time_columns..exit.ncols())
            .find(|&column| exit.column(column).iter().all(|&entry| entry == 1.0));
        let hazards = vec![hazard; causes.len()]
            .into_iter()
            .enumerate()
            .map(|(cause, hazard)| {
                let center = fit.beta.slice(s![causes[cause].clone()]).to_owned();
                LinearExposure::at(hazard.with_events(own_events(cause)), level, &center)
            })
            .collect::<Result<Vec<_>, String>>()?;

        let armed = fit.artifacts.jeffreys_arming_evidence.is_some();
        let jeffreys = armed.then(|| {
            let block = |cause| CauseSpecificRoystonParmarBlock {
                age_entry: age_entry.clone(),
                age_exit: age_exit.clone(),
                event_target: own_events(cause),
                sampleweight: prior_weights.clone(),
                x_entry: Arc::clone(&entry),
                x_exit: Arc::clone(&exit),
                x_derivative: Arc::clone(&exit_rate),
                offset_eta_entry: log_hazard.entry_offset.clone(),
                offset_eta_exit: log_hazard.exit_offset.clone(),
                offset_derivative_exit: log_hazard.exit_rate_offset.clone(),
                derivative_floor: survival_derivative_guard_for_likelihood(mode),
                structural_time_columns: if rising { time_columns } else { 0 },
            };
            let family =
                CauseSpecificRoystonParmarFamily::new((0..causes.len()).map(block).collect())?;
            let designs = vec![DesignMatrix::from(Arc::clone(&exit)); causes.len()];
            Ok::<_, String>((family, FittedJeffreysPrior::of_fit(fit, designs)?))
        });
        Ok(Self { hazards, causes, jeffreys: jeffreys.transpose()?, prior: SavedPrior::of_fit(fit)? })
    }

    /// Buffers for the other methods. Each thread that evaluates the posterior owns one.
    pub fn workspace(&self) -> Vec<SurvivalPosteriorWorkspace> {
        self.hazards.iter().map(|hazard| hazard.model.posterior_workspace()).collect()
    }

    /// The log density at `v` up to a constant, with its gradient in `v`. `None` where there is
    /// none. An error is a failed evaluation, which leaves the density open.
    pub fn log_density(
        &self,
        v: &Array1<f64>,
        workspace: &mut [SurvivalPosteriorWorkspace],
        gradient: &mut Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let mut beta = v.clone();
        let (mut value, mut slopes) = (0.0, Array1::zeros(v.len()));
        let hazards = || self.hazards.iter().zip(&self.causes);
        for ((hazard, own), workspace) in hazards().zip(workspace.iter_mut()) {
            let Some(of_hazard) = hazard.log_likelihood(
                beta.slice_mut(s![own.clone()]),
                workspace,
                slopes.slice_mut(s![own.clone()]),
            )?
            else {
                return Ok(None);
            };
            value += of_hazard;
        }
        let likelihood = match &self.jeffreys {
            None => (value, slopes),
            Some((family, prior)) => {
                let state = |own: &Range<usize>| ParameterBlockState {
                    beta: beta.slice(s![own.clone()]).to_owned(),
                    // This family reads its predictors off its own designs.
                    eta: Array1::zeros(0),
                };
                let states: Vec<_> = self.causes.iter().map(state).collect();
                match prior.add_to(family, &states, (value, slopes)) {
                    Ok(Some(likelihood)) => likelihood,
                    Ok(None) => return Ok(None),
                    Err(error) if error.is_trial_point_infeasible() => return Ok(None),
                    Err(error) => return Err(error.to_string()),
                }
            }
        };
        let Some(value) = self.prior.log_posterior(&beta, likelihood, gradient) else {
            return Ok(None);
        };
        for ((hazard, own), workspace) in hazards().zip(workspace.iter()) {
            hazard.pull_back(gradient.slice_mut(s![own.clone()]), workspace);
        }
        Ok(Some(value))
    }

    /// Replace `v` by the coefficients there.
    pub fn to_coefficients(
        &self,
        mut v: ArrayViewMut1<'_, f64>,
        workspace: &mut [SurvivalPosteriorWorkspace],
    ) {
        for ((hazard, own), workspace) in self.hazards.iter().zip(&self.causes).zip(workspace) {
            hazard.to_coefficients(v.slice_mut(s![own.clone()]), workspace);
        }
    }
}

/// One hazard in the coordinates `v`.
struct LinearExposure {
    model: WorkingModelSurvival,
    /// The column of ones. Without one the coordinates are the coefficients everywhere.
    level: Option<usize>,
    events: f64,
    /// `ln G(β) = origin + slopeᵀv`.
    origin: f64,
    slope: Array1<f64>,
}

impl LinearExposure {
    /// The coordinates that agree with the coefficients at `center`.
    fn at(
        model: WorkingModelSurvival,
        level: Option<usize>,
        center: &Array1<f64>,
    ) -> Result<Self, String> {
        let mut workspace = model.posterior_workspace();
        model
            .log_posterior_and_gradient(center, &mut workspace, &mut Array1::zeros(center.len()))
            .map_err(|error| format!("the likelihood at the fitted coefficients: {error}"))?;
        let (exposure, gradient) = workspace.exposure();
        let slope = gradient / exposure;
        let origin = exposure.ln() - slope.dot(center);
        Ok(Self { events: model.weighted_events(), model, level, origin, slope })
    }

    /// Replace `v` by the coefficients there. Returns their log likelihood and writes its slopes in
    /// them. `None` where there is none.
    fn log_likelihood(
        &self,
        mut v: ArrayViewMut1<'_, f64>,
        workspace: &mut SurvivalPosteriorWorkspace,
        mut slopes: ArrayViewMut1<'_, f64>,
    ) -> Result<Option<f64>, String> {
        let mut at_v = Array1::zeros(v.len());
        let value =
            match self.model.log_posterior_and_gradient(&v.to_owned(), workspace, &mut at_v) {
                Err(error) if error.is_outside_the_likelihood() => return Ok(None),
                value => value.map_err(|error| error.to_string())?,
            };
        slopes.assign(&at_v);
        let Some(level) = self.level else {
            return Ok(Some(value));
        };
        let (exposure, exposure_gradient) = workspace.exposure();
        let excess = exposure.ln() - self.origin - self.slope.dot(&v);
        v[level] -= excess;
        // Taking `r` off the level leaves `e^{−r}` of the exposure.
        let lost = -(-excess).exp_m1();
        slopes.scaled_add(lost, exposure_gradient);
        Ok(Some(value + lost * exposure - self.events * excess))
    }

    /// From the slopes in the coefficients to those in `v`, where [`Self::log_likelihood`] was
    /// evaluated last.
    fn pull_back(
        &self,
        mut slopes: ArrayViewMut1<'_, f64>,
        workspace: &SurvivalPosteriorWorkspace,
    ) {
        if let Some(level) = self.level {
            let (exposure, exposure_gradient) = workspace.exposure();
            let along = slopes[level];
            slopes.scaled_add(-along / exposure, exposure_gradient);
            slopes.scaled_add(along, &self.slope);
        }
    }

    fn to_coefficients(
        &self,
        mut v: ArrayViewMut1<'_, f64>,
        workspace: &mut SurvivalPosteriorWorkspace,
    ) {
        if let Some(level) = self.level {
            let exposure = self.model.exposure(v.view(), workspace);
            v[level] -= exposure.ln() - self.origin - self.slope.dot(&v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_orchestration::{FitConfig, fit_formula_to_payload};
    use crate::saved_prior::assert_posterior_of_fit;
    use crate::survival::{SurvivalPredictEstimand, SurvivalPredictRequest, fitted_survival_rows};

    /// Rows that enter late, are censored, weigh differently and carry offsets, for one hazard and
    /// for two, with a baseline of splines and a Weibull one. In the last fit the group `g` has no
    /// events of the second type and no penalty, which arms its Jeffreys prior.
    #[test]
    fn saved_hazard_posterior_has_the_slope_and_curvature_of_the_fit() {
        for (likelihood, terms, types) in [
            ("transformation", "x", 1),
            ("weibull", "s(x)", 1),
            ("transformation", "x", 2),
            ("weibull", "x + linear(g, double_penalty=false)", 2),
        ] {
            let name = format!("{likelihood}, {terms}, {types} types of event");
            let armed = terms.contains("linear(g");
            let rows = (0..400).map(|i| {
                let at = f64::from(i);
                let uniform = |step: f64| (0.5 + step * at).fract();
                let x = -1.0 + at / 200.0;
                let g = i >= 300;
                let offset = 0.2 * f64::from(i % 3);
                let failure = |step: f64, slope: f64| {
                    (-uniform(step).ln() / (0.2 * (slope * x + offset).exp())).powf(0.8)
                };
                let first = failure(0.618_033_988_75, 0.6);
                let second = match (types, armed && g) {
                    (2, false) => failure(0.754_877_666_25, -0.4),
                    _ => f64::INFINITY,
                };
                let window = 1.0 + 9.0 * uniform(0.569_840_290_99);
                let exit = first.min(second).min(window);
                let entry = if i % 4 == 0 { 0.3 * exit } else { 0.0 };
                let event = if exit == window { 0 } else { 1 + i32::from(second < first) };
                let [event, weight, g] =
                    [event, 1 + i % 2, i32::from(g)].map(|value| f64::from(value));
                [entry, exit, event, x, weight, offset, g]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            });
            let headers = ["entry", "exit", "event", "x", "w", "o", "g"];
            let data = gam_data::encode_recordswith_inferred_schema(
                headers.map(str::to_string).to_vec(),
                rows.collect(),
            )
            .expect("encoded rows");
            let config = FitConfig {
                survival_likelihood: Some(likelihood.to_string()),
                weight_column: Some("w".to_string()),
                offset_column: Some("o".to_string()),
                ..FitConfig::default()
            };
            let formula = format!("Surv(entry, exit, event) ~ {terms}");
            let payload = fit_formula_to_payload(formula, &data, &config)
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
            let events = column("event").mapv(|event| event as u8);
            let mut posterior =
                HazardPosterior::of_saved(&model, rows, &events, &column("w"))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            let fit = model.unified().expect("a saved fit");
            assert_eq!(fit.artifacts.jeffreys_arming_evidence.is_some(), armed, "{name}");

            // Away from the fit: the slope in the coordinates, and the coefficients they stand for.
            let mut workspace = posterior.workspace();
            let evaluated = |value: Result<Option<f64>, String>| {
                value.expect("an evaluation").expect("a density")
            };
            let v = fit.beta.mapv(|beta| 0.9 * beta + 0.03);
            let mut gradient = Array1::zeros(v.len());
            let value =
                evaluated(posterior.log_density(&v, &mut workspace, &mut gradient));
            let mut unused = Array1::zeros(v.len());
            for j in 0..v.len() {
                let mut at = |step: f64| {
                    let mut moved = v.clone();
                    moved[j] += step;
                    evaluated(posterior.log_density(&moved, &mut workspace, &mut unused))
                };
                let slope = (at(1e-5) - at(-1e-5)) / 2e-5;
                assert!(
                    (gradient[j] - slope).abs() < 1e-4 * (1.0 + slope.abs()),
                    "{name}: slope {j} is {}, not {slope}",
                    gradient[j]
                );
            }
            let mut beta = v.clone();
            posterior.to_coefficients(beta.view_mut(), &mut workspace);
            for (hazard, own) in posterior.hazards.iter_mut().zip(&posterior.causes) {
                let own = s![own.clone()];
                let exposure = hazard.model.exposure(beta.slice(own), &mut workspace[0]).ln();
                let linear = hazard.origin + hazard.slope.dot(&v.slice(own));
                assert!((exposure - linear).abs() < 1e-10, "{name}: {exposure}, not {linear}");
                // From here on the coordinates are the coefficients.
                assert!(hazard.level.take().is_some(), "{name}: a level");
            }
            let there =
                evaluated(posterior.log_density(&beta, &mut workspace, &mut unused));
            assert!((value - there).abs() < 1e-8 * (1.0 + there.abs()), "{name}: {value}, {there}");

            assert_posterior_of_fit(&name, fit, |beta, gradient| {
                posterior
                    .log_density(beta, &mut posterior.workspace(), gradient)
                    .expect("an evaluation")
            });
        }
    }
}
