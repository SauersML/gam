//! The event-window probability `P(T > exit | T > entry, x)` of a latent hazard-multiplier model, at
//! the fitted coefficients and under their posterior.
//!
//! Latent survival and latent binary fits share this law. They differ in whether the window's
//! survival or its complement, the event probability, is presented.

use super::*;
use crate::coefficient_law::{
    FunctionalScale, Functionals, IntegratedRow, NODE_CHUNK_FUNCTIONALS,
};
use crate::fit_orchestration::PreparedSurvivalTimeStack;
use crate::survival::construction::SurvivalTimeBasisConfig;
use crate::survival::lognormal_kernel::{HazardLoading, LatentSurvivalRow, LatentSurvivalRowJet};
use gam_solve::quadrature::QuadratureContext;
use gam_terms::inference::formula_dsl::{parse_formula, parse_surv_interval_response};
use ndarray::Axis;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::ops::Range;

/// The fitted window probability of every row, from which observation generation samples the window's
/// event indicator.
pub struct LatentWindowSurvivalResult {
    pub window_survival: Array1<f64>,
    /// `P(T > t | T > entry, x)` for every row at every requested grid time `t`,
    /// one column per time, when the request carries a time grid; `None`
    /// otherwise.
    pub grid_survival: Option<Array2<f64>>,
    pub likelihood_mode: SurvivalLikelihoodMode,
}

/// The posterior law of `P(T > exit | T > entry, x)` over each row's own window.
pub struct LatentWindowPosterior {
    /// The covariate index `x·β̂ + offset`.
    pub linear_predictor: Array1<f64>,
    /// The probability at the fitted coefficients.
    pub survival_plugin: Array1<f64>,
    /// Its mean under the conditional posterior, whatever covariance the band is asked for.
    pub survival: Array1<f64>,
    pub band: Option<LatentWindowBand>,
}

/// The standard deviation and central interval of a window probability's posterior law.
pub struct LatentWindowBand {
    pub standard_error: Array1<f64>,
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
}

/// The right ends of the rows of a `SurvInterval(L, R, event)` fit, whose exits are `left`. A row
/// without an event is censored at `L`, and its own `R` is not read.
fn interval_right_ends(
    req: &SurvivalPredictRequest<'_>,
    left: &Array1<f64>,
) -> Result<Option<Array1<f64>>, SurvivalPredictError> {
    let response = parse_formula(&req.model.formula).map_err(|error| error.to_string())?.response;
    let columns = parse_surv_interval_response(&response).map_err(|error| error.to_string())?;
    let Some((_, right, event)) = columns else {
        return Ok(None);
    };
    let right = req.data.column(resolve_role_col(req.col_map, &right, "interval right")?);
    let event = req.data.column(resolve_role_col(req.col_map, &event, "survival event")?);
    let end = |row: usize| match (left[row], right[row]) {
        (left, _) if event[row] < 0.5 => Ok(left),
        (left, right) if right.is_finite() && right > left => Ok(right),
        (left, right) => Err(SurvivalPredictError::InvalidInput {
            reason: format!("row {row} has the interval ({left}, {right}], which is not one"),
        }),
    };
    (0..left.len()).map(end).collect::<Result<_, _>>().map(Some)
}

/// A saved latent-window model on a request's rows.
pub(super) struct LatentWindows {
    mode: SurvivalLikelihoodMode,
    fit: UnifiedFitResult,
    /// The coefficients of the covariate and the time block.
    mean: Range<usize>,
    time: Range<usize>,
    /// The coefficient `log σ` of a fit that learned the hazard multiplier's scale.
    log_sigma: Option<usize>,
    covariates: DesignMatrix,
    offset: Array1<f64>,
    raw_entry: Array1<f64>,
    entry: Array1<f64>,
    exit: Array1<f64>,
    basis: SurvivalTimeBasisConfig,
    baseline: SurvivalBaselineConfig,
    anchor: f64,
    sigma: f64,
    loading: HazardLoading,
    quadrature: QuadratureContext,
}

impl LatentWindows {
    pub(super) fn new(req: &SurvivalPredictRequest<'_>) -> Result<Self, SurvivalPredictError> {
        let (model, data) = (req.model, req.data);
        let missing = |reason: &str| SurvivalPredictError::MissingFitMetadata {
            reason: format!("saved latent-window model is missing its {reason}"),
        };
        let mode = require_saved_survival_likelihood_mode(model)?;
        if !matches!(
            mode,
            SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary
        ) {
            return Err(SurvivalPredictError::UnsupportedConfiguration {
                reason: format!(
                    "latent-window prediction requires latent or latent-binary likelihood mode, got {}",
                    survival_likelihood_modename(mode)
                ),
            });
        }
        if model.has_baseline_time_wiggle() {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason:
                    "saved latent survival/binary model contains forbidden baseline timewiggle metadata"
                        .to_string(),
            });
        }
        if req.noise_offset.iter().any(|value| *value != 0.0) {
            return Err(SurvivalPredictError::InvalidInput {
                reason: "latent-window survival has no secondary offset coordinate".to_string(),
            });
        }

        let (covariates, offset) = covariate_block(
            req,
            &model.resolved_termspec,
            "resolved_termspec",
            req.primary_offset,
        )?;
        let columns = resolve_saved_survival_time_columns(model, req.col_map)?;
        let (entry, exit) = window_times(req)?;

        let frailty = model
            .family_state
            .frailty()
            .ok_or_else(|| missing("hazard-multiplier frailty"))?;
        let (sigma, loading) =
            fixed_latent_hazard_frailty(frailty, "saved latent-window prediction")
                .map_err(|reason| SurvivalPredictError::MissingFitMetadata { reason })?;
        let fit = fit_result_from_saved_model_for_prediction(model)?;
        let block = |role: BlockRole| {
            let mut start = 0;
            fit.blocks.iter().find_map(|block| {
                let range = start..start + block.beta.len();
                start = range.end;
                (block.role == role).then_some(range)
            })
        };
        let mean = block(BlockRole::Mean).ok_or_else(|| missing("mean coefficient block"))?;
        let time = block(BlockRole::Time).ok_or_else(|| missing("time coefficient block"))?;
        let log_sigma = block(BlockRole::Scale).map(|range| range.start);
        if mean.len() != covariates.ncols() {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "latent-window mean/design mismatch: beta has {} coefficients but design has {} columns",
                    mean.len(),
                    covariates.ncols()
                ),
            });
        }
        Ok(Self {
            mode,
            mean,
            time,
            log_sigma,
            covariates,
            offset,
            raw_entry: (0..data.nrows())
                .map(|row| columns.row_entry_time(data, row))
                .collect(),
            entry: entry.into(),
            exit: exit.into(),
            basis: load_survival_time_basis_config_from_model(model)?,
            baseline: saved_survival_runtime_baseline_config(model)?,
            anchor: model
                .survival_time_anchor
                .ok_or_else(|| missing("survival_time_anchor"))?,
            sigma,
            loading,
            quadrature: QuadratureContext::new(),
            fit,
        })
    }

    /// The anchored time basis and the loaded and unloaded offsets over one window per row.
    fn time_stack(
        &self,
        entry: &Array1<f64>,
        exit: &Array1<f64>,
    ) -> Result<PreparedSurvivalTimeStack, SurvivalPredictError> {
        let mut time_build = build_survival_time_basis(entry, exit, self.basis.clone(), None)?;
        let resolved = resolved_survival_time_basis_config_from_build(
            &time_build.basisname,
            time_build.degree,
            time_build.knots.as_ref(),
            time_build.keep_cols.as_ref(),
        )?;
        center_survival_time_designs_at_anchor(
            &mut time_build.x_entry_time,
            &mut time_build.x_exit_time,
            &evaluate_survival_time_basis_row(self.anchor, &resolved)?,
        )?;
        require_structural_survival_time_basis(
            &time_build.basisname,
            "saved latent-window prediction",
        )?;
        let stack = prepare_survival_time_stack(
            entry,
            exit,
            &self.baseline,
            self.mode,
            None,
            self.anchor,
            survival_derivative_guard_for_likelihood(self.mode),
            &time_build,
            None,
            Some(self.loading),
        )?;
        let (width, columns) = (self.time.len(), stack.time_design_exit.ncols());
        if width != columns {
            let hint = stale_weibull_time_basis_hint(&time_build.basisname, width == columns + 1);
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "latent-window time/design mismatch: beta has {width} coefficients but design \
                     has {columns} columns{hint}"
                ),
            });
        }
        Ok(stack)
    }

    /// The baseline and covariate blocks of the fitted rows of `req`, the request `self` is of.
    pub(super) fn fitted_rows(
        self,
        req: &SurvivalPredictRequest<'_>,
    ) -> Result<LatentWindowRows, SurvivalPredictError> {
        let stack = self.time_stack(&self.entry, &self.exit)?;
        let right = interval_right_ends(req, &self.exit)?
            .map(|right| self.time_stack(&self.entry, &right))
            .transpose()?;
        Ok(LatentWindowRows {
            right: right.map(|right| IntervalRightEnds {
                design: right.time_design_exit,
                offset: right.eta_offset_exit,
                unloaded_mass: right.unloaded_mass_exit,
            }),
            time: EntryExitBlock {
                entry: stack.time_design_entry,
                exit: stack.time_design_exit,
                exit_rate: stack.time_design_derivative_exit,
                entry_offset: stack.eta_offset_entry,
                exit_offset: stack.eta_offset_exit,
                exit_rate_offset: stack.derivative_offset_exit,
            },
            covariates: self.covariates,
            offset: self.offset,
            unloaded_mass_entry: stack.unloaded_mass_entry,
            unloaded_mass_exit: stack.unloaded_mass_exit,
            unloaded_hazard_exit: stack.unloaded_hazard_exit,
        })
    }

    fn linear_predictor(&self) -> Array1<f64> {
        let beta = self.fit.beta.slice(s![self.mean.clone()]).to_owned();
        self.covariates.dot(&beta) + &self.offset
    }

    /// `P(T > exit | T > entry)` over one row's window, whose log cumulative loaded hazards are
    /// `q_entry` and `q_exit`.
    fn survival(
        &self,
        stack: &PreparedSurvivalTimeStack,
        row: usize,
        [eta, q_entry, q_exit]: [f64; 3],
        sigma: f64,
    ) -> Result<f64, SurvivalPredictError> {
        let window = LatentSurvivalRow::right_censored(
            q_entry.exp(),
            q_exit.exp(),
            stack.unloaded_mass_entry[row],
            stack.unloaded_mass_exit[row],
        );
        let value = LatentSurvivalRowJet::evaluate(&self.quadrature, &window, eta, sigma)
            .map_err(|error| SurvivalPredictError::NumericalFailure {
                reason: format!("latent-window row {row} evaluation failed: {error}"),
            })?
            .log_lik
            .exp();
        if !(0.0..=1.0).contains(&value) {
            return Err(SurvivalPredictError::NumericalFailure {
                reason: format!(
                    "latent-window row {row} produced invalid conditional survival {value}"
                ),
            });
        }
        Ok(value)
    }

    fn at_fitted_coefficients(
        &self,
        stack: &PreparedSurvivalTimeStack,
    ) -> Result<Array1<f64>, SurvivalPredictError> {
        let beta = self.fit.beta.slice(s![self.time.clone()]).to_owned();
        let eta = self.linear_predictor();
        let q_entry = stack.time_design_entry.dot(&beta) + &stack.eta_offset_entry;
        let q_exit = stack.time_design_exit.dot(&beta) + &stack.eta_offset_exit;
        (0..eta.len())
            .into_par_iter()
            .map(|row| {
                self.survival(stack, row, [eta[row], q_entry[row], q_exit[row]], self.sigma)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Array1::from)
    }

    /// The posterior law of each row's window survival under `covariance_mode`, with its central
    /// interval at `level`.
    fn posterior(
        &self,
        stack: &PreparedSurvivalTimeStack,
        covariance_mode: InferenceCovarianceMode,
        level: Option<f64>,
    ) -> Result<Vec<IntegratedRow>, SurvivalPredictError> {
        let law = coefficient_law(&self.fit, covariance_mode)?;
        let functionals = Functionals {
            scales: vec![FunctionalScale::Bounded],
            banded: level.map(|_| 0).into_iter().collect(),
            level: level.unwrap_or(0.5),
            sums: Vec::new(),
        };
        let rows = self.entry.len();
        let mut out = Vec::with_capacity(rows);
        for start in (0..rows).step_by(NODE_CHUNK_FUNCTIONALS) {
            let chunk = start..(start + NODE_CHUNK_FUNCTIONALS).min(rows);
            let on_chunk = |design: &DesignMatrix, offset: &Array1<f64>, block: &Range<usize>| {
                let design = design
                    .try_row_chunk(chunk.clone())
                    .map_err(|error| error.to_string())?;
                let offset = offset.slice(s![chunk.clone()]).insert_axis(Axis(1)).to_owned();
                Ok::<_, String>((design, offset, block.clone()))
            };
            let indices = [
                on_chunk(&self.covariates, &self.offset, &self.mean)?,
                on_chunk(&stack.time_design_entry, &stack.eta_offset_entry, &self.time)?,
                on_chunk(&stack.time_design_exit, &stack.eta_offset_exit, &self.time)?,
            ];
            out.extend(law.integrate(
                chunk.len(),
                &functionals,
                &|nodes| {
                    let indices = indices.each_ref().map(|(design, offset, block)| {
                        design.dot(&nodes.slice(s![.., block.clone()]).t()) + offset
                    });
                    let sigma = match self.log_sigma {
                        Some(column) => nodes.column(column).mapv(f64::exp),
                        None => Array1::from_elem(nodes.nrows(), self.sigma),
                    };
                    Ok((indices, sigma))
                },
                &|(indices, sigma): &([Array2<f64>; 3], Array1<f64>), node, row, values| {
                    let [eta, q_entry, q_exit] = indices.each_ref().map(|index| index[[row, node]]);
                    // A fit on no constraint has a normal law, whose far tail lets the cumulative
                    // hazard fall: such a window holds no event.
                    values[0] = self
                        .survival(
                            stack,
                            start + row,
                            [eta, q_entry, q_exit.max(q_entry)],
                            sigma[node],
                        )
                        .unwrap_or(f64::NAN);
                },
            )?);
        }
        Ok(out)
    }
}

/// Evaluate the saved latent hazard-multiplier law over the rows' own windows,
/// and over every requested grid time.
///
/// It replays the persisted covariate design, anchored time basis,
/// loaded/unloaded baseline decomposition, fitted mean/time coefficients, and
/// fixed lognormal hazard multiplier. A grid time `t` closes each row's
/// window at `t` instead of at its exit, so a row with no entry column gives the
/// fitted survival curve `S(t | x)`.
pub fn predict_latent_window_survival(
    req: SurvivalPredictRequest<'_>,
) -> Result<LatentWindowSurvivalResult, SurvivalPredictError> {
    if let Some(grid) = req.time_grid {
        if grid.is_empty() {
            return Err(SurvivalPredictError::InvalidInput {
                reason: "latent-window time_grid must contain at least one time".to_string(),
            });
        }
        if let Some(index) = grid.iter().position(|time| !(time.is_finite() && *time >= 0.0)) {
            return Err(SurvivalPredictError::InvalidInput {
                reason: format!(
                    "latent-window time_grid requires finite non-negative times (index {index})"
                ),
            });
        }
    }
    if req.with_uncertainty || req.estimand != SurvivalPredictEstimand::Plugin {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: "the fitted latent-window law is the plug-in; its posterior is \
                     predict_latent_window_posterior"
                .to_string(),
        });
    }
    let windows = LatentWindows::new(&req)?;
    let over = |entry: &Array1<f64>, exit: &Array1<f64>| {
        windows.at_fitted_coefficients(&windows.time_stack(entry, exit)?)
    };
    let window_survival = over(&windows.entry, &windows.exit)?;
    // One grid column at a time: each row's window closes at the grid time, so
    // memory stays at one window per row however long the grid.
    let n = window_survival.len();
    let grid_survival = req
        .time_grid
        .map(|grid| -> Result<Array2<f64>, SurvivalPredictError> {
            let mut grid_survival = Array2::<f64>::zeros((n, grid.len()));
            let mut entry = Array1::<f64>::zeros(n);
            let mut exit = Array1::<f64>::zeros(n);
            for (column, &time) in grid.iter().enumerate() {
                for row in 0..n {
                    if time < windows.entry[row] {
                        return Err(SurvivalPredictError::InvalidInput {
                            reason: format!(
                                "latent-window grid time {time} precedes row {row}'s entry {}; P(T > t | T > entry) needs t >= entry",
                                windows.entry[row]
                            ),
                        });
                    }
                    (entry[row], exit[row]) =
                        normalize_survival_time_pair(windows.raw_entry[row], time, row)?;
                }
                grid_survival.column_mut(column).assign(&over(&entry, &exit)?);
            }
            Ok(grid_survival)
        })
        .transpose()?;
    Ok(LatentWindowSurvivalResult {
        window_survival,
        grid_survival,
        likelihood_mode: windows.mode,
    })
}

/// The posterior mean of each row's window survival and, at `level`, its standard deviation and
/// central interval under `covariance_mode`. `level` alone asks for the band: `req.estimand` and
/// `req.with_uncertainty` are not consulted.
///
/// Both read the posterior the fit reports, truncated to the cone its cumulative hazard is monotone
/// on.
pub fn predict_latent_window_posterior(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: InferenceCovarianceMode,
    level: Option<f64>,
) -> Result<LatentWindowPosterior, SurvivalPredictError> {
    if req.time_grid.is_some() || level.is_some_and(|level| !(level > 0.0 && level < 1.0)) {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: format!(
                "a latent-window posterior covers each row's own window, at a level strictly inside \
                 (0, 1); got level {level:?} and {} grid times",
                req.time_grid.map_or(0, <[f64]>::len)
            ),
        });
    }
    let windows = LatentWindows::new(&req)?;
    let stack = windows.time_stack(&windows.entry, &windows.exit)?;
    let conditional = covariance_mode == InferenceCovarianceMode::Conditional;
    let point = windows.posterior(
        &stack,
        InferenceCovarianceMode::Conditional,
        level.filter(|_| conditional),
    )?;
    let corrected = match level {
        Some(_) if !conditional => Some(windows.posterior(&stack, covariance_mode, level)?),
        _ => None,
    };
    let law = corrected.as_ref().unwrap_or(&point);
    Ok(LatentWindowPosterior {
        linear_predictor: windows.linear_predictor(),
        survival_plugin: windows.at_fitted_coefficients(&stack)?,
        survival: point.iter().map(|row| row.moments[0].mean()).collect(),
        band: level.map(|_| LatentWindowBand {
            standard_error: law.iter().map(|row| row.moments[0].variance().sqrt()).collect(),
            lower: law.iter().map(|row| row.bands[0].0).collect(),
            upper: law.iter().map(|row| row.bands[0].1).collect(),
        }),
    })
}
