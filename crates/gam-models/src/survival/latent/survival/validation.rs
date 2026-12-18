//! What a latent fit refuses of its inputs before it builds anything from them.

use super::*;

/// Checks the frailty, the lengths, the weights, the rows that have weight and the shape of the time
/// block, and returns the spread and the loading of the frailty. The answers of a row without weight
/// are never read.
pub(super) fn validate_latent_inputs(
    data: ArrayView2<'_, f64>,
    spec: &LatentSurvivalTermSpec,
    frailty: &FrailtySpec,
) -> Result<(FrailtyScale, HazardLoading), LatentSurvivalError> {
    let name = spec.response.name();
    let invalid = |reason: String| LatentSurvivalError::InvalidDataset { reason };
    let (scale, loading) = latent_hazard_frailty(frailty, name)?;
    if spec.response == LatentResponse::EventByExit && matches!(scale, FrailtyScale::Learned { .. })
    {
        return Err(LatentSurvivalError::InvalidFrailty {
            reason: format!("{name} requires a fixed hazard-multiplier sigma"),
        });
    }

    let n = data.nrows();
    if n == 0 {
        return Err(invalid(format!("{name} requires a non-empty dataset")));
    }
    let time = &spec.time_block;
    for (part, length) in [
        ("entry ages", spec.age_entry.len()),
        ("exit ages", spec.age_exit.len()),
        ("event targets", spec.event_target.len()),
        ("weights", spec.weights.len()),
        ("unloaded entry masses", spec.unloaded_mass_entry.len()),
        ("unloaded exit masses", spec.unloaded_mass_exit.len()),
        ("unloaded exit hazards", spec.unloaded_hazard_exit.len()),
        ("mean offsets", spec.mean_offset.len()),
        ("entry time offsets", time.offset_entry.len()),
        ("exit time offsets", time.offset_exit.len()),
        ("time derivative offsets", time.derivative_offset_exit.len()),
    ] {
        if length != n {
            return Err(invalid(format!("{name} has {n} data rows but {length} {part}")));
        }
    }
    let width = time.design_exit.ncols();
    for (part, design) in [
        ("entry", &time.design_entry),
        ("exit", &time.design_exit),
        ("derivative", &time.design_derivative_exit),
    ] {
        let shape = (design.nrows(), design.ncols());
        if shape != (n, width) {
            return Err(invalid(format!(
                "{name} {part} time design has shape {shape:?}, expected {:?}",
                (n, width)
            )));
        }
    }
    if !(spec.derivative_guard.is_finite() && spec.derivative_guard >= 0.0) {
        return Err(invalid(format!(
            "{name} derivative_guard must be finite and >= 0, got {}",
            spec.derivative_guard
        )));
    }

    let weights = ValidatedLikelihoodWeights::new(&spec.weights, name)?;
    for row in (0..n).filter(|&row| weights.at(row) > 0.0) {
        let refuse = |reason: String| Err(invalid(format!("{name} row {} has {reason}", row + 1)));
        let (entry, exit) = (spec.age_entry[row], spec.age_exit[row]);
        if !(entry.is_finite() && exit.is_finite() && 0.0 <= entry && entry <= exit) {
            return refuse(format!("invalid delayed-entry bounds: entry={entry}, exit={exit}"));
        }
        let event = spec.event_target[row];
        let interval = spec.response == LatentResponse::EventTime
            && event == LATENT_SURVIVAL_EVENT_INTERVAL;
        if event > 1 && !interval {
            return refuse(format!("invalid event target {event}; expected 0 or 1"));
        }
        let unloaded = [
            spec.unloaded_mass_entry[row],
            spec.unloaded_mass_exit[row],
            spec.unloaded_hazard_exit[row],
        ];
        let [mass_entry, mass_exit, hazard_exit] = unloaded;
        let sound = unloaded.iter().all(|part| part.is_finite() && *part >= 0.0);
        if !(sound && mass_entry <= mass_exit) {
            return refuse(format!(
                "invalid unloaded hazard decomposition: entry_mass={mass_entry}, exit_mass={mass_exit}, exit_hazard={hazard_exit}"
            ));
        }
        validate_unloaded_components_for_loading(name, row, loading, unloaded)?;
    }
    Ok((scale, loading))
}

/// A hazard that the frailty multiplies as a whole has no part without it.
pub(super) fn validate_unloaded_components_for_loading(
    name: &str,
    row: usize,
    loading: HazardLoading,
    unloaded: [f64; 3],
) -> Result<(), LatentSurvivalError> {
    let [mass_entry, mass_exit, hazard_exit] = unloaded;
    if matches!(loading, HazardLoading::Full) && unloaded.iter().any(|&part| part != 0.0) {
        return Err(LatentSurvivalError::InvalidDataset {
            reason: format!(
                "{name} row {} uses full hazard loading, so unloaded components must be exactly zero; got entry_mass={mass_entry}, exit_mass={mass_exit}, exit_hazard={hazard_exit}",
                row + 1
            ),
        });
    }
    Ok(())
}
