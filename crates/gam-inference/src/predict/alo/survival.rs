//! Leave-one-out replay of the saved survival likelihoods.

use gam_models::sigma_link::exp_sigma_inverse_from_eta_scalar;
use gam_models::quadrature::QuadratureContext;
use gam_models::survival::latent::{
    LATENT_SURVIVAL_EVENT_INTERVAL, fixed_latent_hazard_frailty,
};
use gam_models::survival::predict::{
    FittedSurvivalBlocks, LatentWindowRows, LocationScaleRows, LogHazardRows, MarginalSlopeRows,
};
use gam_models::survival::{
    CauseSpecificSurvivalAloRowInput, LatentBinaryAloRowInput, LatentSurvivalAloRowInput,
    LatentSurvivalAloSigma, SurvivalLikelihoodMode, SurvivalLocationScaleAloRowInput,
    SurvivalLocationScaleAloWiggleInput,
    cause_specific_survival_alo_row_geometry,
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
        FittedSurvivalBlocks::Latent(blocks) => {
            latent_alo(model, blocks, &rows.entry_at_origin, observations)
        }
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
    let LogHazardRows { causes, log_hazard, .. } = rows;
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
    entry_at_origin: &Array1<bool>,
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
                entry_at_origin: entry_at_origin[row],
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
            entry_at_origin: entry_at_origin[row],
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
                let [entry, exit] = [&basis.entry, &basis.exit].map(|end| {
                    [&end.value, &end.d1, &end.d2, &end.d3].map(|basis| basis_row(basis, row))
                });
                SurvivalLocationScaleAloWiggleInput { beta, entry, exit }
            }),
            link_wiggle: link_wiggle.as_ref().map(|(beta, (entry, exit))| {
                let [entry, exit] = [entry, exit]
                    .map(|end| std::array::from_fn(|order| basis_row(&end[order], row)));
                SurvivalLocationScaleAloWiggleInput { beta, entry, exit }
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
    let event = Array1::from_iter(event_codes(observations, 1)?.into_iter().map(f64::from));
    let n = event.len();
    let replay = replay_saved_survival_marginal_slope_alo(
        model,
        rows,
        entry_at_origin,
        &event,
        &observations.prior_weights,
    )
    .map_err(invalid)?;
    let mut coordinates = Vec::new();
    for (label, width) in replay.blocks {
        let start = coordinates.len();
        coordinates.extend(coefficient_coordinates(n, label, start..start + width));
    }
    multicoordinate_alo(model, n, coordinates, replay.row)
}
