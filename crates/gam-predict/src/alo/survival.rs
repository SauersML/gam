//! Leave-one-out replay of the saved survival likelihoods.

use gam_model_kernels::sigma_link::exp_sigma_inverse_from_eta_scalar;
use gam_models::inference::model::FittedModelError;
use gam_models::quadrature::QuadratureContext;
use gam_models::survival::latent::fixed_latent_hazard_frailty;
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec};
use gam_models::survival::predict::{
    FittedSurvivalBlocks, LatentWindowRows, LocationScaleRows, LogHazardRows, MarginalSlopeRows,
};
use gam_models::survival::{
    CauseSpecificSurvivalAloRowInput, LatentBinaryAloRowInput, LatentSurvivalAloRowInput,
    LatentSurvivalAloSigma, SurvivalLikelihoodMode, SurvivalLocationScaleAloRowInput,
    SurvivalLocationScaleAloTimeWiggleInput, SurvivalLocationScaleAloWiggleInput,
    SurvivalMarginalSlopeSavedAloReplayInput, cause_specific_survival_alo_row_geometry,
    latent_binary_alo_row_geometry, latent_survival_alo_row_geometry,
    replay_saved_survival_marginal_slope_alo, require_saved_survival_likelihood_mode,
    survival_derivative_guard_for_likelihood, survival_event_code_from_value,
    survival_location_scale_alo_row_geometry, survival_location_scale_time_wiggle_basis_authority,
};
use gam_problem::BlockRole;
use gam_solve::model_types::UnifiedFitResult;
use ndarray::Axis;
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use super::*;

pub(super) fn compute_saved_survival_alo(
    model: &FittedModel,
    rows: &FittedSurvivalRows,
    observations: &SavedAloObservations<'_>,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let n = rows.entry_at_origin.len();
    if observations.response.len() != n || observations.prior_weights.len() != n {
        return Err(invalid(format!(
            "saved survival ALO row mismatch: rows={n}, response={}, weights={}",
            observations.response.len(),
            observations.prior_weights.len(),
        )));
    }
    match &rows.blocks {
        FittedSurvivalBlocks::LogHazard(blocks) => {
            log_hazard_alo(model, blocks, &rows.entry_at_origin, observations)
        }
        FittedSurvivalBlocks::LocationScale(blocks) => {
            location_scale_alo(model, blocks, &rows.entry_at_origin, observations)
        }
        FittedSurvivalBlocks::MarginalSlope(blocks) => {
            marginal_slope_alo(model, blocks, &rows.entry_at_origin, observations)
        }
        FittedSurvivalBlocks::Latent(blocks) => latent_alo(model, blocks, observations),
    }
}

/// Each row's event code, `0` when censored and at most `causes`.
fn event_codes(
    observations: &SavedAloObservations<'_>,
    causes: usize,
) -> Result<Vec<u8>, EstimationError> {
    let response = observations.response.iter().enumerate();
    response
        .map(|(row, &value)| {
            let code = survival_event_code_from_value(value, row).map_err(invalid)?;
            if usize::from(code) > causes {
                return Err(invalid(format!(
                    "saved survival ALO row {row} has event code {code}, but the model has \
                     {causes} causes"
                )));
            }
            Ok(code)
        })
        .collect()
}

fn fitted(model: &FittedModel) -> Result<&UnifiedFitResult, EstimationError> {
    let fit = model.payload().fit_result.as_ref();
    fit.ok_or_else(|| invalid("saved survival ALO requires a canonical fitted coefficient state"))
}

/// The coefficients of the block fitted for `role`.
fn block_range(fit: &UnifiedFitResult, role: BlockRole) -> Option<Range<usize>> {
    let mut start = 0;
    fit.blocks.iter().find_map(|block| {
        let range = start..start + block.beta.len();
        start = range.end;
        (block.role == role).then_some(range)
    })
}

fn require_block(fit: &UnifiedFitResult, role: BlockRole) -> Result<Range<usize>, EstimationError> {
    let missing = || invalid(format!("saved survival ALO is missing its {} block", role.name()));
    block_range(fit, role).ok_or_else(missing)
}

/// A local coordinate: its name, its row design and the coefficients that design spans.
type Coordinate = (String, DesignMatrix, Range<usize>);

fn coordinate(name: &str, design: &DesignMatrix, range: &Range<usize>) -> Coordinate {
    (name.to_string(), design.clone(), range.clone())
}

/// One coordinate per coefficient of `range`, which the row program reads directly.
fn coefficient_coordinates(
    rows: usize,
    label: &'static str,
    range: Range<usize>,
) -> impl Iterator<Item = Coordinate> {
    let design = constant_scalar_design(rows);
    range.enumerate().map(move |(index, column)| {
        (format!("{label}[{index}]"), design.clone(), column..column + 1)
    })
}

/// A row's observed information, score and coordinate values.
type RowGeometry = (Array2<f64>, Array1<f64>, Array1<f64>);

fn replay(
    model: &FittedModel,
    coordinates: Vec<Coordinate>,
    rows: usize,
    row: impl Fn(usize) -> Result<RowGeometry, String> + Sync,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let class = PredictModelClass::Survival;
    let geometry = require_saved_geometry(model, class, fitted(model)?.beta.len())?;
    let replayed = (0..rows)
        .into_par_iter()
        .map(|index| {
            row(index).map_err(|reason| invalid(format!("saved survival ALO row {index}: {reason}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut observed_hessians = Vec::with_capacity(rows);
    let mut scores = Vec::with_capacity(rows);
    let mut values = Vec::with_capacity(rows);
    for (observed_hessian, score, value) in replayed {
        observed_hessians.push(observed_hessian);
        scores.push(score);
        values.push(value);
    }
    let mut names = Vec::with_capacity(coordinates.len());
    let mut designs = Vec::with_capacity(coordinates.len());
    let mut ranges = Vec::with_capacity(coordinates.len());
    for (name, design, range) in coordinates {
        names.push(name);
        designs.push(design);
        ranges.push(range);
    }
    compute_saved_multicoordinate_core(
        class,
        names,
        designs,
        ranges,
        geometry,
        observed_hessians,
        scores,
        values,
    )
}

fn log_hazard_alo(
    model: &FittedModel,
    rows: &LogHazardRows,
    entry_at_origin: &Array1<bool>,
    observations: &SavedAloObservations<'_>,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let LogHazardRows { causes, log_hazard } = rows;
    let fit = fitted(model)?;
    let events = event_codes(observations, causes.len())?;
    let fitted_values: Vec<[Array1<f64>; 3]> = causes
        .iter()
        .map(|cause| log_hazard.at(fit.beta.slice(s![cause.clone()])))
        .collect();
    let mut coordinates = Vec::with_capacity(3 * causes.len());
    for (index, cause) in causes.iter().enumerate() {
        let prefix = if causes.len() == 1 {
            String::new()
        } else {
            format!("cause[{}].", index + 1)
        };
        for (name, design) in [
            ("eta-exit", &log_hazard.exit),
            ("eta-entry", &log_hazard.entry),
            ("derivative-exit", &log_hazard.exit_rate),
        ] {
            coordinates.push(coordinate(&format!("{prefix}{name}"), design, cause));
        }
    }
    let width = coordinates.len();
    replay(model, coordinates, events.len(), |row| {
        let mut observed_hessian = Array2::zeros((width, width));
        let mut score = Array1::zeros(width);
        let mut values = Array1::zeros(width);
        for (cause, [entry, exit, exit_rate]) in fitted_values.iter().enumerate() {
            let local = [exit[row], entry[row], exit_rate[row]];
            let geometry =
                cause_specific_survival_alo_row_geometry(CauseSpecificSurvivalAloRowInput {
                    eta_exit: local[0],
                    eta_entry: local[1],
                    derivative_exit: local[2],
                    prior_weight: observations.prior_weights[row],
                    entry_active: !entry_at_origin[row],
                    event: usize::from(events[row]) == cause + 1,
                })
                .map_err(|reason| format!("cause {}: {reason}", cause + 1))?;
            for left in 0..3 {
                values[3 * cause + left] = local[left];
                score[3 * cause + left] = geometry.nll_score[left];
                for right in 0..3 {
                    observed_hessian[[3 * cause + left, 3 * cause + right]] =
                        geometry.observed_hessian[left][right];
                }
            }
        }
        Ok((observed_hessian, score, values))
    })
}

fn latent_alo(
    model: &FittedModel,
    rows: &LatentWindowRows,
    observations: &SavedAloObservations<'_>,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let LatentWindowRows {
        time,
        covariates,
        offset,
        unloaded_mass_entry,
        unloaded_mass_exit,
        unloaded_hazard_exit,
    } = rows;
    let fit = fitted(model)?;
    let events = event_codes(observations, 1)?;
    let time_range = require_block(fit, BlockRole::Time)?;
    let mean_range = require_block(fit, BlockRole::Mean)?;
    let [q_entry, q_exit, qdot_exit] = time.at(fit.beta.slice(s![time_range.clone()]));
    let mu = covariates.dot(&fit.beta.slice(s![mean_range.clone()]).to_owned()) + offset;
    let frailty = model.payload().family_state.frailty();
    let frailty = frailty.ok_or_else(|| invalid("saved latent ALO is missing its frailty"))?;
    let (sigma, hazard_loading) =
        fixed_latent_hazard_frailty(frailty, "saved latent ALO").map_err(invalid)?;
    let quadrature = QuadratureContext::new();
    let mut coordinates = vec![
        coordinate("q-entry", &time.entry, &time_range),
        coordinate("q-exit", &time.exit, &time_range),
    ];
    let mode = require_saved_survival_likelihood_mode(model)
        .map_err(|error| invalid(format!("saved survival ALO likelihood mode: {error}")))?;
    if mode == SurvivalLikelihoodMode::LatentBinary {
        coordinates.push(coordinate("mu", covariates, &mean_range));
        return replay(model, coordinates, events.len(), |row| {
            let geometry = latent_binary_alo_row_geometry(LatentBinaryAloRowInput {
                quadrature: &quadrature,
                hazard_loading,
                event: events[row],
                prior_weight: observations.prior_weights[row],
                q_entry: q_entry[row],
                q_exit: q_exit[row],
                mu: mu[row],
                sigma,
                unloaded_mass_entry: unloaded_mass_entry[row],
                unloaded_mass_exit: unloaded_mass_exit[row],
            })?;
            Ok((geometry.observed_hessian, geometry.nll_score, geometry.coordinate_values))
        });
    }
    coordinates.push(coordinate("qdot-exit", &time.exit_rate, &time_range));
    coordinates.push(coordinate("mu", covariates, &mean_range));
    // The row program's own coordinates. The fourth is the right end of an interval-censored row,
    // which a saved fit never has.
    let mut live = vec![0, 1, 2, 4];
    let sigma = match block_range(fit, BlockRole::Scale) {
        Some(range) => {
            let log_sigma = fit.beta[range.start];
            coordinates.push(("log-sigma".to_string(), constant_scalar_design(events.len()), range));
            live.push(5);
            LatentSurvivalAloSigma::LearnedLogScale(log_sigma)
        }
        None => LatentSurvivalAloSigma::Fixed(sigma),
    };
    replay(model, coordinates, events.len(), |row| {
        let geometry = latent_survival_alo_row_geometry(LatentSurvivalAloRowInput {
            quadrature: &quadrature,
            hazard_loading,
            event_code: events[row],
            prior_weight: observations.prior_weights[row],
            q_entry: q_entry[row],
            q_exit: q_exit[row],
            qdot_exit: qdot_exit[row],
            q_right: q_exit[row],
            mu: mu[row],
            sigma,
            unloaded_mass_entry: unloaded_mass_entry[row],
            unloaded_mass_exit: unloaded_mass_exit[row],
            unloaded_mass_right: 0.0,
            unloaded_hazard_exit: unloaded_hazard_exit[row],
        })?;
        Ok((
            geometry.observed_hessian.select(Axis(0), &live).select(Axis(1), &live),
            geometry.nll_score.select(Axis(0), &live),
            geometry.coordinate_values.select(Axis(0), &live),
        ))
    })
}

/// Row `index` of a basis.
fn basis_row(basis: &Array2<f64>, index: usize) -> &[f64] {
    basis.row(index).to_slice().expect("a basis is stored by row")
}

fn location_scale_alo(
    model: &FittedModel,
    rows: &LocationScaleRows,
    entry_at_origin: &Array1<bool>,
    observations: &SavedAloObservations<'_>,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let LocationScaleRows {
        time,
        location,
        log_scale,
    } = rows;
    let fit = fitted(model)?;
    let events = event_codes(observations, 1)?;
    let n = events.len();
    let runtime = model
        .saved_prediction_runtime()
        .map_err(|error| invalid(format!("saved location-scale survival ALO runtime: {error}")))?;
    let inverse_link = runtime.inverse_link.ok_or_else(|| {
        invalid("saved location-scale survival ALO is missing its resolved inverse link")
    })?;
    let time_range = require_block(fit, BlockRole::Time)?;
    let location_range = require_block(fit, BlockRole::Threshold)?;
    let log_scale_range = require_block(fit, BlockRole::Scale)?;
    let wiggle_start = time_range.start + time.exit.ncols();
    let transform_range = time_range.start..wiggle_start;
    let [h_entry, h_exit, hdot_exit] = time.at(fit.beta.slice(s![transform_range.clone()]));
    let [location_entry, location_exit, location_rate] =
        location.at(fit.beta.slice(s![location_range.clone()]));
    let [log_scale_entry, log_scale_exit, log_scale_rate] =
        log_scale.at(fit.beta.slice(s![log_scale_range.clone()]));

    let time_wiggle = match &runtime.baseline_time_wiggle {
        None => None,
        Some(wiggle) => Some((
            wiggle.beta.as_slice(),
            survival_location_scale_time_wiggle_basis_authority(
                h_entry.view(),
                h_exit.view(),
                &Array1::from(wiggle.knots.clone()),
                wiggle.degree,
                time_range.end - wiggle_start,
            )
            .map_err(|reason| {
                invalid(format!("saved location-scale survival ALO time wiggle: {reason}"))
            })?,
        )),
    };
    let link_wiggle = match &runtime.link_wiggle {
        None => None,
        Some(wiggle) => {
            // The wiggle's basis and its first three derivatives where the residual index is `q₀`.
            let orders = |location: &Array1<f64>,
                          log_scale: &Array1<f64>|
             -> Result<[Array2<f64>; 4], FittedModelError> {
                let q0 = -location * &log_scale.mapv(exp_sigma_inverse_from_eta_scalar);
                wiggle.derivative_q0(&q0)?;
                let basis = |derivative_order| {
                    wiggle.constrained_basis(
                        &q0,
                        BasisOptions {
                            derivative_order,
                            ..BasisOptions::value()
                        },
                    )
                };
                Ok([basis(0)?, basis(1)?, basis(2)?, basis(3)?])
            };
            let ends = orders(&location_entry, &log_scale_entry)
                .and_then(|entry| Ok((entry, orders(&location_exit, &log_scale_exit)?)))
                .map_err(|error| {
                    invalid(format!("saved location-scale survival ALO link wiggle: {error}"))
                })?;
            Some((wiggle.beta.as_slice(), ends))
        }
    };

    // A transform the fit removed has no coefficients; its coordinates are held at zero.
    let fixed = DesignMatrix::from(Array2::<f64>::zeros((n, 1)));
    let removed = transform_range.is_empty();
    let transform = |name: &str, design: &DesignMatrix| {
        if removed {
            coordinate(name, &fixed, &(0..1))
        } else {
            coordinate(name, design, &transform_range)
        }
    };
    let mut coordinates = vec![
        transform("time-base-entry", &time.entry),
        transform("time-base-exit", &time.exit),
        transform("time-base-derivative-exit", &time.exit_rate),
        coordinate("threshold-exit", &location.exit, &location_range),
        coordinate("threshold-entry", &location.entry, &location_range),
        coordinate("threshold-derivative-exit", &location.exit_rate, &location_range),
        coordinate("log-sigma-exit", &log_scale.exit, &log_scale_range),
        coordinate("log-sigma-entry", &log_scale.entry, &log_scale_range),
        coordinate("log-sigma-derivative-exit", &log_scale.exit_rate, &log_scale_range),
    ];
    coordinates.extend(coefficient_coordinates(n, "time-wiggle", wiggle_start..time_range.end));
    if let Some(range) = block_range(fit, BlockRole::LinkWiggle) {
        coordinates.extend(coefficient_coordinates(n, "link-wiggle", range));
    }

    let derivative_guard =
        survival_derivative_guard_for_likelihood(SurvivalLikelihoodMode::LocationScale);
    replay(model, coordinates, n, |row| {
        let geometry = survival_location_scale_alo_row_geometry(SurvivalLocationScaleAloRowInput {
            inverse_link: &inverse_link,
            prior_weight: observations.prior_weights[row],
            event: f64::from(events[row]),
            derivative_guard,
            h_entry: h_entry[row],
            h_exit: h_exit[row],
            hdot_exit: hdot_exit[row],
            eta_threshold_exit: location_exit[row],
            eta_threshold_entry: location_entry[row],
            eta_threshold_derivative_exit: location_rate[row],
            eta_log_sigma_exit: log_scale_exit[row],
            eta_log_sigma_entry: log_scale_entry[row],
            eta_log_sigma_derivative_exit: log_scale_rate[row],
            entry_active: !entry_at_origin[row],
            time_wiggle: time_wiggle.as_ref().map(|(beta, basis)| {
                SurvivalLocationScaleAloTimeWiggleInput {
                    beta,
                    entry_basis: basis_row(&basis.entry.value, row),
                    entry_basis_d1: basis_row(&basis.entry.d1, row),
                    entry_basis_d2: basis_row(&basis.entry.d2, row),
                    entry_basis_d3: basis_row(&basis.entry.d3, row),
                    exit_basis: basis_row(&basis.exit.value, row),
                    exit_basis_d1: basis_row(&basis.exit.d1, row),
                    exit_basis_d2: basis_row(&basis.exit.d2, row),
                    exit_basis_d3: basis_row(&basis.exit.d3, row),
                }
            }),
            link_wiggle: link_wiggle.as_ref().map(|(beta, (entry, exit))| {
                SurvivalLocationScaleAloWiggleInput {
                    beta,
                    entry_basis: basis_row(&entry[0], row),
                    entry_basis_d1: basis_row(&entry[1], row),
                    entry_basis_d2: basis_row(&entry[2], row),
                    entry_basis_d3: basis_row(&entry[3], row),
                    exit_basis: basis_row(&exit[0], row),
                    exit_basis_d1: basis_row(&exit[1], row),
                    exit_basis_d2: basis_row(&exit[2], row),
                    exit_basis_d3: basis_row(&exit[3], row),
                }
            }),
        })?;
        Ok((geometry.observed_hessian, geometry.nll_score, geometry.coordinate_values))
    })
}

fn marginal_slope_alo(
    model: &FittedModel,
    rows: &MarginalSlopeRows,
    entry_at_origin: &Array1<bool>,
    observations: &SavedAloObservations<'_>,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let MarginalSlopeRows {
        time,
        marginal,
        marginal_offset,
        slope,
        slope_follow_up,
        slope_offset,
        score,
        local_law_conditioning,
    } = rows;
    let event = Array1::from_iter(event_codes(observations, 1)?.into_iter().map(f64::from));
    let n = event.len();

    let payload = model.payload();
    let fit = payload.fit_result.as_ref().ok_or_else(|| {
        invalid("saved survival marginal-slope ALO requires a canonical fitted coefficient state")
    })?;
    let runtime = model.saved_prediction_runtime().map_err(|error| {
        invalid(format!(
            "saved survival marginal-slope ALO runtime: {error}"
        ))
    })?;
    let expected_blocks = 3
        + usize::from(runtime.score_warp.is_some())
        + usize::from(runtime.link_deviation.is_some())
        + usize::from(payload.influence_absorber_width.is_some());
    if fit.blocks.len() != expected_blocks {
        return Err(invalid(format!(
            "saved survival marginal-slope ALO expects {expected_blocks} coefficient blocks, got {}",
            fit.blocks.len(),
        )));
    }
    let time_beta = &fit.blocks[0].beta;
    let marginal_beta = &fit.blocks[1].beta;
    let slope_beta = &fit.blocks[2].beta;
    if time.entry.ncols() != time_beta.len()
        || marginal.ncols() != marginal_beta.len()
        || slope.ncols() != slope_beta.len()
    {
        return Err(invalid(format!(
            "saved survival marginal-slope ALO raw design/beta mismatch: time={}/{}, marginal={}/{}, slope={}/{}",
            time.entry.ncols(),
            time_beta.len(),
            marginal.ncols(),
            marginal_beta.len(),
            slope.ncols(),
            slope_beta.len(),
        )));
    }
    let mut cursor = 3usize;
    let score_warp_beta = runtime.score_warp.as_ref().map(|_| {
        let beta = &fit.blocks[cursor].beta;
        cursor += 1;
        beta
    });
    let link_deviation_beta = runtime.link_deviation.as_ref().map(|_| {
        let beta = &fit.blocks[cursor].beta;
        cursor += 1;
        beta
    });
    let influence_beta = payload.influence_absorber_width.map(|_| {
        let beta = &fit.blocks[cursor].beta;
        cursor += 1;
        beta
    });
    if cursor != fit.blocks.len() {
        return Err(invalid(
            "saved survival marginal-slope ALO coefficient topology did not consume every fitted block",
        ));
    }

    // gam#2768: the fitted coefficients are defined on the CALIBRATED latent
    // axis, so an ALO replay that stopped at the normalization would replay a
    // different model than the one that was fitted. The replay reads each row's
    // score through the saved model's own map (gam#3016), with the conditioning
    // span the ALO input's own marginal design — the same block the fit regressed
    // z on, and the same one the predictor slices out of its q-design.
    let normalized_z = model
        .fitted_latent_score(
            score,
            marginal,
            "saved survival marginal-slope ALO",
        )
        .map_err(|error| invalid(error.to_string()))?;
    let time_wiggle_knots = payload
        .baseline_timewiggle_knots
        .as_ref()
        .map(|knots| Array1::from_vec(knots.clone()));
    let time_wiggle_ncols = payload
        .beta_baseline_timewiggle
        .as_ref()
        .map_or(0, Vec::len);
    if payload.survival_marginal_slope_joint_latent_law.is_some() {
        return Err(invalid(
            "saved survival marginal-slope ALO does not replay a model anchored on the joint \
             latent law of K ≥ 2 scores: its row program is the per-score anchored vector \
             program, which this single-score replay does not build (gam#2929)",
        ));
    }
    let saved_score_covariance = payload
        .survival_marginal_slope_score_covariance
        .as_ref()
        .ok_or_else(|| {
            invalid(
                "saved survival marginal-slope ALO is missing its exact scalar score covariance",
            )
        })?;
    if saved_score_covariance.len() != 1 || saved_score_covariance[0].len() != 1 {
        return Err(invalid(format!(
            "saved survival marginal-slope ALO scalar score covariance must be 1x1, got {} rows with widths {:?}",
            saved_score_covariance.len(),
            saved_score_covariance
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
        )));
    }
    let score_variance = saved_score_covariance[0][0];
    let influence_design = match payload.influence_absorber_design.as_ref() {
        None => None,
        Some(rows) => {
            let width = payload.influence_absorber_width.ok_or_else(|| {
                invalid("saved survival marginal-slope ALO influence design has no persisted width")
            })?;
            if rows.len() != n || rows.iter().any(|row| row.len() != width) {
                return Err(invalid(format!(
                    "saved survival marginal-slope ALO influence design is not {n}x{width}"
                )));
            }
            Some(
                Array2::from_shape_vec(
                    (n, width),
                    rows.iter().flat_map(|row| row.iter().copied()).collect(),
                )
                .map_err(|error| invalid(format!("saved influence design shape: {error}")))?,
            )
        }
    };
    let gaussian_frailty_sd = match payload.family_state.frailty() {
        Some(FrailtySpec::None) => None,
        Some(FrailtySpec::GaussianShift {
            scale: FrailtyScale::Fixed { sigma },
        }) => Some(*sigma),
        Some(frailty) => {
            return Err(invalid(format!(
                "saved survival marginal-slope ALO has a fitted frailty state forbidden by the marginal-slope schema: {frailty:?}"
            )));
        }
        None => {
            return Err(invalid(
                "saved survival marginal-slope ALO is missing its fitted frailty state",
            ));
        }
    };

    let replay =
        replay_saved_survival_marginal_slope_alo(SurvivalMarginalSlopeSavedAloReplayInput {
            design_entry: &time.entry,
            design_exit: &time.exit,
            design_derivative_exit: &time.exit_rate,
            offset_entry: &time.entry_offset,
            offset_exit: &time.exit_offset,
            derivative_offset_exit: &time.exit_rate_offset,
            entry_at_origin,
            marginal_design: marginal,
            marginal_offset,
            slope_design: slope,
            slope_follow_up: slope_follow_up
                .as_ref()
                .map(|(entry, derivative_exit)| (entry, derivative_exit)),
            slope_offset,
            latent_z: &normalized_z,
            event: &event,
            prior_weights: observations.prior_weights,
            score_variance,
            derivative_guard: gam_models::survival::survival_derivative_guard_for_likelihood(
                SurvivalLikelihoodMode::MarginalSlope,
            ),
            time_wiggle_knots: time_wiggle_knots.as_ref(),
            time_wiggle_degree: payload.baseline_timewiggle_degree,
            time_wiggle_ncols,
            time_beta,
            marginal_beta,
            slope_beta,
            score_warp_beta,
            link_deviation_beta,
            influence_beta,
            score_warp_runtime: runtime.score_warp.as_ref(),
            link_deviation_runtime: runtime.link_deviation.as_ref(),
            influence_design: influence_design.as_ref(),
            gaussian_frailty_sd,
            latent_measure: payload.latent_measure.as_ref(),
            local_law_conditioning: local_law_conditioning.as_ref(),
        })
        .map_err(|reason| {
            invalid(format!(
                "saved survival marginal-slope ALO replay: {reason}"
            ))
        })?;
    let parameter_dimension = fit.beta.len();
    let geometry = require_saved_geometry(model, PredictModelClass::Survival, parameter_dimension)?;
    if replay.block_dimensions.iter().sum::<usize>() != parameter_dimension {
        return Err(invalid(format!(
            "saved survival marginal-slope ALO row program has {} raw coefficients; fit has {parameter_dimension}",
            replay.block_dimensions.iter().sum::<usize>(),
        )));
    }
    let coordinate_names = replay
        .block_dimensions
        .iter()
        .enumerate()
        .flat_map(|(block, &width)| {
            let label = match block {
                0 => "time",
                1 => "marginal",
                2 => "slope",
                _ if runtime.score_warp.is_some() && block == 3 => "score-warp",
                _ if runtime.link_deviation.is_some()
                    && block == 3 + usize::from(runtime.score_warp.is_some()) =>
                {
                    "link-deviation"
                }
                _ => "influence-absorber",
            };
            (0..width)
                .map(move |coefficient| format!("{label}[{coefficient}]"))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let coordinate_designs = (0..parameter_dimension)
        .map(|_| constant_scalar_design(n))
        .collect::<Vec<_>>();
    let coordinate_ranges = (0..parameter_dimension)
        .map(|coefficient| coefficient..coefficient + 1)
        .collect::<Vec<_>>();
    let observed_hessians = replay
        .rows
        .iter()
        .map(|row| row.observed_hessian.clone())
        .collect::<Vec<_>>();
    let scores = replay
        .rows
        .iter()
        .map(|row| row.nll_score.clone())
        .collect::<Vec<_>>();
    let coordinate_values = replay
        .rows
        .into_iter()
        .map(|row| row.coordinate_values)
        .collect::<Vec<_>>();
    compute_saved_multicoordinate_core(
        PredictModelClass::Survival,
        coordinate_names,
        coordinate_designs,
        coordinate_ranges,
        geometry,
        observed_hessians,
        scores,
        coordinate_values,
    )
}
