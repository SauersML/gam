//! The rows of a saved survival likelihood: the affine blocks each family's row program reads, over
//! one entry-to-exit window per row.

use std::ops::Range;

use ndarray::ArrayView1;

use super::latent_window::LatentWindows;
use super::*;
use crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD;
use crate::survival::construction::replay_slope_follow_up_designs;

/// An affine block at each row's entry and exit, and its time derivative at the exit.
pub struct EntryExitBlock {
    pub entry: DesignMatrix,
    pub exit: DesignMatrix,
    pub exit_rate: DesignMatrix,
    pub entry_offset: Array1<f64>,
    pub exit_offset: Array1<f64>,
    pub exit_rate_offset: Array1<f64>,
}

impl EntryExitBlock {
    /// Its entry value, exit value and exit rate at the coefficients `beta`.
    pub fn at(&self, beta: ArrayView1<'_, f64>) -> [Array1<f64>; 3] {
        let beta = beta.to_owned();
        [
            self.entry.dot(&beta) + &self.entry_offset,
            self.exit.dot(&beta) + &self.exit_offset,
            self.exit_rate.dot(&beta) + &self.exit_rate_offset,
        ]
    }

    /// Give the block further coefficients, after those it has.
    pub(super) fn append(
        &mut self,
        entry: DesignMatrix,
        exit: DesignMatrix,
        exit_rate: DesignMatrix,
    ) -> Result<(), String> {
        for (design, columns) in [
            (&mut self.entry, entry),
            (&mut self.exit, exit),
            (&mut self.exit_rate, exit_rate),
        ] {
            *design = DesignMatrix::hstack(vec![design.clone(), columns])?;
        }
        Ok(())
    }
}

/// A saved survival model's likelihood on a table.
pub struct FittedSurvivalRows {
    /// The rows whose likelihood has no entry factor (#2695).
    pub entry_at_origin: Array1<bool>,
    pub blocks: FittedSurvivalBlocks,
}

pub enum FittedSurvivalBlocks {
    /// Transformation and Weibull.
    LogHazard(LogHazardRows),
    LocationScale(LocationScaleRows),
    MarginalSlope(MarginalSlopeRows),
    /// Latent survival and latent binary.
    Latent(LatentWindowRows),
}

/// The log cumulative hazard, on each cause's own coefficients.
pub struct LogHazardRows {
    pub causes: Vec<Range<usize>>,
    pub log_hazard: EntryExitBlock,
}

pub struct LocationScaleRows {
    /// The time transform without its wiggle, whose basis is evaluated at the transform itself.
    pub time: EntryExitBlock,
    pub location: EntryExitBlock,
    pub log_scale: EntryExitBlock,
}

pub struct MarginalSlopeRows {
    /// The coefficients of a time wiggle have zero columns: the row program evaluates it.
    pub time: EntryExitBlock,
    pub marginal: DesignMatrix,
    pub marginal_offset: Array1<f64>,
    pub slope: DesignMatrix,
    /// The slope's entry and exit-rate designs, where it varies along follow-up (gam#2765).
    pub slope_follow_up: Option<(DesignMatrix, DesignMatrix)>,
    pub slope_offset: Array1<f64>,
    pub score: Array1<f64>,
    /// The covariates a local latent law mixes over (gam#2929).
    pub local_law_conditioning: Option<Array2<f64>>,
}

pub struct LatentWindowRows {
    pub time: EntryExitBlock,
    /// The right ends of the intervals of a `SurvInterval(L, R, event)` fit, whose exit is `L`.
    pub right: Option<IntervalRightEnds>,
    pub covariates: DesignMatrix,
    pub offset: Array1<f64>,
    pub unloaded_mass_entry: Array1<f64>,
    pub unloaded_mass_exit: Array1<f64>,
    pub unloaded_hazard_exit: Array1<f64>,
}

/// The loaded index and the unloaded mass at the right end of each row's interval.
pub struct IntervalRightEnds {
    pub design: DesignMatrix,
    pub offset: Array1<f64>,
    pub unloaded_mass: Array1<f64>,
}

/// Rebuild the rows `req.model`'s likelihood has on `req`'s table. Only the table and the offsets of
/// `req` are read.
pub fn fitted_survival_rows(
    req: &SurvivalPredictRequest<'_>,
) -> Result<FittedSurvivalRows, SurvivalPredictError> {
    let (entry, exit) = window_times(req)?;
    let (entry, exit) = (Array1::from(entry), Array1::from(exit));
    let blocks = match require_saved_survival_likelihood_mode(req.model)? {
        SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull => {
            FittedSurvivalBlocks::LogHazard(LogHazardModel::new(req)?.fitted_rows(&entry, &exit)?)
        }
        SurvivalLikelihoodMode::LocationScale => FittedSurvivalBlocks::LocationScale(
            LocationScaleModel::new(req)?.fitted_rows(&entry, &exit)?,
        ),
        SurvivalLikelihoodMode::MarginalSlope => {
            FittedSurvivalBlocks::MarginalSlope(marginal_slope_rows(req, &entry, &exit)?)
        }
        SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary => {
            FittedSurvivalBlocks::Latent(LatentWindows::new(req)?.fitted_rows(req)?)
        }
    };
    Ok(FittedSurvivalRows {
        entry_at_origin: entry.map(|entry| *entry <= ENTRY_AT_ORIGIN_THRESHOLD),
        blocks,
    })
}

fn marginal_slope_rows(
    req: &SurvivalPredictRequest<'_>,
    entry: &Array1<f64>,
    exit: &Array1<f64>,
) -> Result<MarginalSlopeRows, SurvivalPredictError> {
    let model = req.model;
    let missing = |what: &str| SurvivalPredictError::MissingFitMetadata {
        reason: format!("saved survival marginal-slope model is missing its {what}"),
    };
    let mut time = TimeDesign::of_model(model, SurvivalLikelihoodMode::MarginalSlope, None)?
        .window(entry, exit)?;
    if let Some(wiggle) = &model.beta_baseline_timewiggle {
        let zeros = DesignMatrix::from(Array2::<f64>::zeros((exit.len(), wiggle.len())));
        time.append(zeros.clone(), zeros.clone(), zeros)?;
    }
    let (marginal, marginal_offset) = covariate_block(
        req,
        &model.resolved_termspec,
        "resolved_termspec",
        req.primary_offset,
    )?;
    let (slope, slope_offset) = covariate_block(
        req,
        &model.resolved_slopespec().cloned(),
        "resolved_slopespec",
        req.noise_offset,
    )?;
    let slope_offset =
        slope_offset + model.baseline_slope.ok_or_else(|| missing("slope baseline"))?;
    let (slope, slope_follow_up) = match &model.slope_time_basis {
        None => (slope, None),
        Some(basis) => {
            let replay = replay_slope_follow_up_designs(entry, exit, basis, &slope)?;
            (replay.exit, Some((replay.entry, replay.derivative_exit)))
        }
    };
    let score = model.z_column().ok_or_else(|| missing("score column"))?;
    Ok(MarginalSlopeRows {
        time,
        marginal,
        marginal_offset,
        slope,
        slope_follow_up,
        slope_offset,
        score: req.data.column(resolve_role_col(req.col_map, score, "z")?).to_owned(),
        local_law_conditioning:
            crate::inference::predict_input::build_marginal_slope_local_auxiliary_matrix(
                model,
                req.data,
                req.col_map,
            )
            .map_err(|error| error.to_string())?,
    })
}
