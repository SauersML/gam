//! Leave-one-out replay of the saved survival likelihoods.

use gam_models::sigma_link::exp_sigma_inverse_from_eta_scalar;
use gam_models::quadrature::QuadratureContext;
use gam_models::survival::latent::{
    LATENT_SURVIVAL_EVENT_INTERVAL, fixed_latent_hazard_frailty,
};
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
use ndarray::Axis;

use super::*;

pub(super) fn compute_saved_survival_alo(
    model: &FittedModel,
    rows: &FittedSurvivalRows,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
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
    observations: &SavedAloObservations,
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

fn log_hazard_alo(
    model: &FittedModel,
    rows: &LogHazardRows,
    entry_at_origin: &Array1<bool>,
    observations: &SavedAloObservations,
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
    multicoordinate_alo(model, events.len(), coordinates, |row| {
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
        Ok(AloRowGeometry {
            nll_score: score,
            observed_hessian,
            coordinate_values: values,
        })
    })
}

fn latent_alo(
    model: &FittedModel,
    rows: &LatentWindowRows,
    observations: &SavedAloObservations,
) -> Result<SavedModelAloDiagnostics, EstimationError> {
    let LatentWindowRows {
        time,
        right,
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
    let time_beta = fit.beta.slice(s![time_range.clone()]).to_owned();
    let [q_entry, q_exit, qdot_exit] = time.at(time_beta.view());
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
        return multicoordinate_alo(model, events.len(), coordinates, |row| {
            latent_binary_alo_row_geometry(LatentBinaryAloRowInput {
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
            })
        });
    }
    coordinates.push(coordinate("qdot-exit", &time.exit_rate, &time_range));
    // The row program's own coordinates. The fourth is the right end of an interval, which only an
    // interval-censored fit has.
    let mut live = vec![0, 1, 2];
    if let Some(right) = right {
        coordinates.push(coordinate("q-right", &right.design, &time_range));
        live.push(3);
    }
    let right = right.as_ref();
    let right =
        right.map(|right| (right.design.dot(&time_beta) + &right.offset, &right.unloaded_mass));
    coordinates.push(coordinate("mu", covariates, &mean_range));
    live.push(4);
    let sigma = match block_range(fit, BlockRole::Scale) {
        Some(range) => {
            let log_sigma = fit.beta[range.start];
            coordinates.push(("log-sigma".to_string(), constant_scalar_design(events.len()), range));
            live.push(5);
            LatentSurvivalAloSigma::LearnedLogScale(log_sigma)
        }
        None => LatentSurvivalAloSigma::Fixed(sigma),
    };
    multicoordinate_alo(model, events.len(), coordinates, |row| {
        let geometry = latent_survival_alo_row_geometry(LatentSurvivalAloRowInput {
            quadrature: &quadrature,
            hazard_loading,
            event_code: match (&right, events[row]) {
                (Some(_), 1) => LATENT_SURVIVAL_EVENT_INTERVAL,
                (_, event) => event,
            },
            prior_weight: observations.prior_weights[row],
            q_entry: q_entry[row],
            q_exit: q_exit[row],
            qdot_exit: qdot_exit[row],
            q_right: right.as_ref().map_or(q_exit[row], |(q_right, _)| q_right[row]),
            mu: mu[row],
            sigma,
            unloaded_mass_entry: unloaded_mass_entry[row],
            unloaded_mass_exit: unloaded_mass_exit[row],
            unloaded_mass_right: right.as_ref().map_or(0.0, |(_, mass)| mass[row]),
            unloaded_hazard_exit: unloaded_hazard_exit[row],
        })?;
        Ok(AloRowGeometry {
            nll_score: geometry.nll_score.select(Axis(0), &live),
            observed_hessian: geometry
                .observed_hessian
                .select(Axis(0), &live)
                .select(Axis(1), &live),
            coordinate_values: geometry.coordinate_values.select(Axis(0), &live),
        })
    })
}

fn location_scale_alo(
    model: &FittedModel,
    rows: &LocationScaleRows,
    entry_at_origin: &Array1<bool>,
    observations: &SavedAloObservations,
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
            // The basis and its first three derivatives where the residual index is `q₀`.
            let at = |location: &Array1<f64>, log_scale: &Array1<f64>| {
                let q0 = -location * &log_scale.mapv(exp_sigma_inverse_from_eta_scalar);
                warp_bases(Some(wiggle), &q0, 3)
            };
            let ends = (at(&location_entry, &log_scale_entry)?, at(&location_exit, &log_scale_exit)?);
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
    multicoordinate_alo(model, n, coordinates, |row| {
        survival_location_scale_alo_row_geometry(SurvivalLocationScaleAloRowInput {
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
        })
    })
}

fn marginal_slope_alo(
    model: &FittedModel,
    rows: &MarginalSlopeRows,
    entry_at_origin: &Array1<bool>,
    observations: &SavedAloObservations,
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
    let fit = fitted(model)?;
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
            prior_weights: &observations.prior_weights,
            score_variance,
            derivative_guard: survival_derivative_guard_for_likelihood(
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
    let labels = ["time", "marginal", "slope"]
        .into_iter()
        .chain(runtime.score_warp.is_some().then_some("score-warp"))
        .chain(runtime.link_deviation.is_some().then_some("link-deviation"))
        .chain(influence_beta.is_some().then_some("influence-absorber"));
    let mut coordinates = Vec::with_capacity(fit.beta.len());
    for (label, &width) in labels.zip(&replay.block_dimensions) {
        let start = coordinates.len();
        coordinates.extend(coefficient_coordinates(n, label, start..start + width));
    }
    if coordinates.len() != fit.beta.len() {
        return Err(invalid(format!(
            "saved survival marginal-slope ALO row program has {} raw coefficients; fit has {}",
            coordinates.len(),
            fit.beta.len(),
        )));
    }
    multicoordinate_alo(model, n, coordinates, replay.row)
}
