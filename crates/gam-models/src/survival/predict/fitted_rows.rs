//! The rows of a saved survival likelihood: the affine blocks each family's row program reads, over
//! one entry-to-exit window per row.

use std::ops::Range;

use ndarray::ArrayView1;

use super::latent_window::LatentWindows;
use super::*;
use crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD;
use crate::survival::marginal_slope::JointLawAtRows;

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
    /// The first of each cause's coefficients, whose columns change along follow-up.
    pub time_columns: usize,
    /// The entry and the exit of each row.
    pub ages: [Array1<f64>; 2],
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
    pub(crate) time: EntryExitBlock,
    pub(crate) marginal: DesignMatrix,
    pub(crate) marginal_offset: Array1<f64>,
    /// The design and the offset of each score's slope.
    pub slopes: Vec<(DesignMatrix, Array1<f64>)>,
    /// The slope's entry and exit-rate designs, where it varies along follow-up (gam#2765).
    pub(crate) slope_follow_up: Option<(DesignMatrix, DesignMatrix)>,
    pub(crate) scores: ScoreRows,
}

/// What a marginal-slope likelihood reads of the scores.
pub(crate) enum ScoreRows {
    /// One score as the table has it, the columns it was conditioned on, and the covariates a local
    /// latent law mixes over.
    One {
        score: Array1<f64>,
        span: Option<Array2<f64>>,
        local_law_conditioning: Option<Array2<f64>>,
    },
    /// Several scores on the axes of the fit, one column each, and their joint law at these rows
    /// (gam#2929).
    Joint { scores: Array2<f64>, law: JointLawAtRows },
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
        SurvivalLikelihoodMode::MarginalSlope => FittedSurvivalBlocks::MarginalSlope(
            MarginalSlopeModel::new(req)?.fitted_rows(&entry, &exit)?,
        ),
        SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary => {
            FittedSurvivalBlocks::Latent(LatentWindows::new(req)?.fitted_rows(req)?)
        }
    };
    Ok(FittedSurvivalRows {
        entry_at_origin: entry.map(|entry| *entry <= ENTRY_AT_ORIGIN_THRESHOLD),
        blocks,
    })
}
