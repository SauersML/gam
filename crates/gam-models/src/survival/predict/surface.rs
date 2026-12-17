//! What the survival families have in common when they predict: the rows and times a request names,
//! and the posterior-mean surfaces integrated from a family's value at coefficient nodes.
//!
//! A family supplies its surfaces at the fit's own coefficients and its posterior moments
//! ([`SurvivalFamily`]); [`posterior_mean`] publishes them.

use std::ops::Range;

use rayon::iter::{IntoParallelIterator, ParallelIterator};

use super::*;
use crate::coefficient_law::{
    CoefficientLaw, FunctionalScale, Functionals, NODE_CHUNK_FUNCTIONALS, NodeLaws,
};
use crate::survival::construction::{SURVIVAL_TIME_FLOOR, SurvivalTimeBasisConfig};

/// Rows a plug-in or closed-form pass takes together.
pub(super) const ROW_CHUNK: usize = 512;

/// The time-dependent part of an index and of its derivative at a set of times, one row per time.
pub(super) struct TimeRows {
    pub(super) level: Array2<f64>,
    pub(super) rate: Array2<f64>,
    pub(super) level_offset: Array1<f64>,
    pub(super) rate_offset: Array1<f64>,
}

impl TimeRows {
    pub(super) fn zeros(times: usize, width: usize) -> Self {
        Self {
            level: Array2::zeros((times, width)),
            rate: Array2::zeros((times, width)),
            level_offset: Array1::zeros(times),
            rate_offset: Array1::zeros(times),
        }
    }
}

/// The saved time basis centered at its anchor, over the parametric baseline.
pub(super) struct TimeDesign {
    pub(super) basis: SurvivalTimeBasisConfig,
    pub(super) anchor: Option<(f64, Array1<f64>)>,
    pub(super) baseline: SurvivalBaselineConfig,
    pub(super) likelihood_mode: SurvivalLikelihoodMode,
    pub(super) inverse_link: Option<InverseLink>,
    pub(super) width: usize,
}

impl TimeDesign {
    pub(super) fn of_model(
        model: &SavedModel,
        likelihood_mode: SurvivalLikelihoodMode,
        inverse_link: Option<InverseLink>,
    ) -> Result<Self, SurvivalPredictError> {
        let unit = Array1::from_elem(1, 1.0_f64);
        let probe = build_survival_time_basis(
            &unit,
            &unit,
            load_survival_time_basis_config_from_model(model)?,
            None,
        )?;
        let basis = resolved_survival_time_basis_config_from_build(
            &probe.basisname,
            probe.degree,
            probe.knots.as_ref(),
            probe.keep_cols.as_ref(),
        )?;
        let weibull = likelihood_mode == SurvivalLikelihoodMode::Weibull;
        if !weibull && !model.has_baseline_time_wiggle() {
            require_structural_survival_time_basis(&probe.basisname, "saved survival prediction")?;
        }
        // The fit centers every time design at its anchor, so the saved coefficients are those of
        // the centered design (gam#2705).
        let width = probe.x_exit_time.ncols();
        let anchor = if width > 0 {
            let time = model
                .survival_time_anchor
                .ok_or_else(|| "saved survival model missing survival_time_anchor".to_string())?;
            Some((time, evaluate_survival_time_basis_row(time, &basis)?))
        } else {
            None
        };
        // A Weibull fit carries its whole baseline in the coefficient of the
        // centered `log t` column. The scale and shape saved beside it restate that baseline for
        // reporting; as an offset they would count it twice (gam#897).
        let baseline = if weibull {
            SurvivalBaselineConfig {
                target: SurvivalBaselineTarget::Linear,
                scale: None,
                shape: None,
                rate: None,
                makeham: None,
            }
        } else {
            saved_survival_runtime_baseline_config(model)?
        };
        Ok(Self {
            basis,
            anchor,
            baseline,
            likelihood_mode,
            inverse_link,
            width,
        })
    }

    /// The block over one window per row, each ending at a strictly positive time.
    pub(super) fn window(
        &self,
        entry: &Array1<f64>,
        exit: &Array1<f64>,
    ) -> Result<EntryExitBlock, SurvivalPredictError> {
        let mut build = build_survival_time_basis(entry, exit, self.basis.clone(), None)?;
        let (mut entry_offset, mut exit_offset, mut exit_rate_offset) =
            build_survival_time_offsets_for_likelihood(
                entry,
                exit,
                &self.baseline,
                self.likelihood_mode,
                self.inverse_link.as_ref(),
            )?;
        if let Some((anchor_time, anchor_row)) = &self.anchor {
            center_survival_time_designs_at_anchor(
                &mut build.x_entry_time,
                &mut build.x_exit_time,
                anchor_row,
            )?;
            add_survival_time_derivative_guard_offset(
                entry,
                exit,
                *anchor_time,
                survival_derivative_guard_for_likelihood(self.likelihood_mode),
                &mut entry_offset,
                &mut exit_offset,
                &mut exit_rate_offset,
            )?;
        }
        Ok(EntryExitBlock {
            entry: build.x_entry_time,
            exit: build.x_exit_time,
            exit_rate: build.x_derivative_time,
            entry_offset,
            exit_offset,
            exit_rate_offset,
        })
    }

    /// Times where the basis changes its polynomial piece.
    pub(super) fn breaks(&self) -> impl Iterator<Item = f64> + '_ {
        let knots = match &self.basis {
            SurvivalTimeBasisConfig::None | SurvivalTimeBasisConfig::Linear => None,
            SurvivalTimeBasisConfig::ISpline { knots, .. } => Some(knots),
        };
        knots.into_iter().flatten().map(|knot| knot.exp())
    }

    /// The rows at strictly positive `times`.
    pub(super) fn rows(&self, times: &[f64]) -> Result<TimeRows, SurvivalPredictError> {
        if times.is_empty() {
            return Ok(TimeRows::zeros(0, self.width));
        }
        let times = Array1::from(times.to_vec());
        let block = self.window(&times, &times)?;
        Ok(TimeRows {
            level: block.exit.to_dense(),
            rate: block.exit_rate.to_dense(),
            level_offset: block.exit_offset,
            rate_offset: block.exit_rate_offset,
        })
    }
}

/// The times a prediction reports, in the caller's order, with what a family tabulates at them. At
/// the origin `S = 1` and `H = h = 0` whatever the coefficients, so a cell there reads no time row.
pub(super) enum ReportedTimes<T> {
    /// Every row at every grid time, of which the positive ones are tabulated.
    Grid {
        times: Vec<f64>,
        cells: Vec<Option<TimeIndex>>,
        rows: T,
    },
    /// Every row at its own exit time, one cell each.
    OwnExit(Vec<Option<TimeIndex>>),
}

impl<T> ReportedTimes<T> {
    pub(super) fn new(
        grid: Option<&[f64]>,
        exit: &[f64],
        tabulate: impl FnOnce(&[f64]) -> Result<T, SurvivalPredictError>,
    ) -> Result<Self, SurvivalPredictError> {
        let Some(grid) = grid else {
            // `normalize_survival_time_pair` puts an exit at time 0 one floor after its entry.
            let after_origin = |&t: &f64| (t > 2.0 * SURVIVAL_TIME_FLOOR).then_some(TimeIndex::OwnRow);
            return Ok(Self::OwnExit(exit.iter().map(after_origin).collect()));
        };
        if grid.is_empty() {
            return Err(SurvivalPredictError::InvalidInput {
                reason: "survival time_grid must contain at least one time".to_string(),
            });
        }
        if let Some(index) = grid.iter().position(|t| !(t.is_finite() && *t >= 0.0)) {
            return Err(SurvivalPredictError::InvalidInput {
                reason: format!(
                    "survival time_grid requires finite non-negative times (index {index})"
                ),
            });
        }
        let mut positive = Vec::with_capacity(grid.len());
        let cells = grid
            .iter()
            .map(|&t| {
                (t > 0.0).then(|| {
                    positive.push(t);
                    TimeIndex::Shared(positive.len() - 1)
                })
            })
            .collect();
        Ok(Self::Grid {
            times: grid.to_vec(),
            cells,
            rows: tabulate(&positive)?,
        })
    }

    /// Reported time columns.
    pub(super) fn columns(&self) -> usize {
        match self {
            Self::Grid { times, .. } => times.len(),
            Self::OwnExit(_) => 1,
        }
    }

    pub(super) fn times(&self, exit: &[f64]) -> Vec<f64> {
        match self {
            Self::Grid { times, .. } => times.clone(),
            Self::OwnExit(_) => exit.to_vec(),
        }
    }

    /// The place in [`Self::rows`] of each column that data row `row` reports, `None` at the origin.
    pub(super) fn cells(&self, row: usize) -> &[Option<TimeIndex>] {
        match self {
            Self::Grid { cells, .. } => cells,
            Self::OwnExit(cells) => std::slice::from_ref(&cells[row]),
        }
    }

    /// What is tabulated at the reported times, `exit` being the same at a chunk's own exits.
    pub(super) fn rows<'c>(&'c self, exit: &'c T) -> &'c T {
        match self {
            Self::Grid { rows, .. } => rows,
            Self::OwnExit(_) => exit,
        }
    }
}

/// Which time row a cell reads.
#[derive(Clone, Copy)]
pub(super) enum TimeIndex {
    /// The same one for every data row.
    Shared(usize),
    /// The data row's own.
    OwnRow,
}

impl TimeIndex {
    pub(super) fn of(self, row: usize) -> usize {
        match self {
            Self::Shared(index) => index,
            Self::OwnRow => row,
        }
    }

    /// The cell's column in a table with one row per data row.
    pub(super) fn column(self) -> usize {
        match self {
            Self::Shared(index) => index,
            Self::OwnRow => 0,
        }
    }
}

/// Every row's entry and exit time, read from the caller's own frame.
pub(super) fn window_times(
    req: &SurvivalPredictRequest<'_>,
) -> Result<(Vec<f64>, Vec<f64>), SurvivalPredictError> {
    let columns = resolve_saved_survival_time_columns(req.model, req.col_map)?;
    let windows = (0..req.data.nrows())
        .into_par_iter()
        .map(|row| {
            normalize_survival_time_pair(
                columns.row_entry_time(req.data, row),
                req.data[[row, columns.exit_col]],
                row,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(windows.into_iter().unzip())
}

/// The design of a saved covariate block on the caller's rows, and its whole offset. Covariates
/// outside the training range are clipped to it before the bases are built.
pub(super) fn covariate_block(
    req: &SurvivalPredictRequest<'_>,
    saved: &Option<TermCollectionSpec>,
    name: &str,
    offset: &Array1<f64>,
) -> Result<(DesignMatrix, Array1<f64>), SurvivalPredictError> {
    if offset.len() != req.data.nrows() {
        return Err(SurvivalPredictError::InvalidInput {
            reason: format!(
                "survival prediction offset length mismatch: rows={}, {name} offset={}",
                req.data.nrows(),
                offset.len()
            ),
        });
    }
    let spec = resolve_termspec_for_prediction(saved, req.training_headers, req.col_map, name)?;
    let clipped = req.model.axis_clip_to_training_ranges(req.data, req.col_map);
    let design = build_term_collection_design(
        clipped.as_ref().map_or(req.data, |frame| frame.view()),
        &spec,
    )
    .map_err(|error| format!("failed to build the {name} prediction design: {error}"))?;
    let offset = design
        .compose_offset(offset.view(), name)
        .map_err(|error| error.to_string())?;
    Ok((design.design, offset))
}

/// A covariate block's rows of one chunk.
pub(super) fn design_rows(
    design: &DesignMatrix,
    rows: Range<usize>,
) -> Result<Array2<f64>, SurvivalPredictError> {
    design
        .try_row_chunk(rows)
        .map_err(|error| SurvivalPredictError::from(format!("survival covariate rows: {error}")))
}

/// `f` over every chunk of at most `size` of `rows` rows, in parallel, in row order, each beside
/// its first row.
pub(super) fn map_row_chunks<T: Send>(
    rows: usize,
    size: usize,
    f: impl Fn(Range<usize>) -> Result<T, SurvivalPredictError> + Sync,
) -> Result<Vec<(usize, T)>, SurvivalPredictError> {
    (0..rows.div_ceil(size))
        .into_par_iter()
        .map(|index| {
            let start = index * size;
            Ok((start, f(start..(start + size).min(rows))?))
        })
        .collect()
}

/// The surfaces of one cause at one coefficient vector, rows × reported times.
pub(super) struct CauseSurfaces {
    pub(super) hazard: Array2<f64>,
    pub(super) survival: Array2<f64>,
    pub(super) cumulative_hazard: Array2<f64>,
    pub(super) linear_predictor: Array1<f64>,
}

impl CauseSurfaces {
    /// Every row alive and event-free, which is the state at the time origin.
    pub(super) fn origin(rows: usize, columns: usize) -> Self {
        Self {
            hazard: Array2::zeros((rows, columns)),
            survival: Array2::ones((rows, columns)),
            cumulative_hazard: Array2::zeros((rows, columns)),
            linear_predictor: Array1::zeros(rows),
        }
    }

    pub(super) fn assign_rows(&mut self, start: usize, part: &Self) {
        let rows = start..start + part.linear_predictor.len();
        self.hazard.slice_mut(s![rows.clone(), ..]).assign(&part.hazard);
        self.survival.slice_mut(s![rows.clone(), ..]).assign(&part.survival);
        self.cumulative_hazard
            .slice_mut(s![rows.clone(), ..])
            .assign(&part.cumulative_hazard);
        self.linear_predictor.slice_mut(s![rows]).assign(&part.linear_predictor);
    }

    /// The single-event result that publishes these surfaces at `times`.
    pub(super) fn into_result(
        self,
        times: Vec<f64>,
        likelihood_mode: SurvivalLikelihoodMode,
    ) -> SurvivalPredictResult {
        SurvivalPredictResult {
            times,
            hazard: self.hazard,
            survival: self.survival,
            cumulative_hazard: self.cumulative_hazard,
            linear_predictor: self.linear_predictor,
            likelihood_mode,
            survival_se: None,
            eta_se: None,
            covariance_source: None,
            survival_plugin: None,
            survival_lower: None,
            survival_upper: None,
        }
    }
}

/// A survival family with one event, on one prediction frame.
pub(super) trait SurvivalFamily {
    /// The surfaces at the fit's own coefficients.
    fn plugin(&self) -> Result<SurvivalPredictResult, SurvivalPredictError>;

    /// The posterior moments, and the central survival band at `band_level`, of every cell under
    /// the coefficient posterior whose covariance is `mode`'s.
    fn moments(
        &self,
        mode: InferenceCovarianceMode,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError>;
}

pub(super) fn coefficient_law(
    fit: &UnifiedFitResult,
    mode: InferenceCovarianceMode,
) -> Result<CoefficientLaw, SurvivalPredictError> {
    CoefficientLaw::of_fit(fit, mode).map_err(|error| SurvivalPredictError::PosteriorCovariance {
        reason: error.to_string(),
    })
}

/// The posterior-mean prediction of `family`, with the posterior standard deviations when
/// `with_uncertainty` is set and the central survival band at `band_level`.
///
/// The point is always the conditional posterior's. `covariance_mode` selects only the law whose
/// spread and band are reported beside it, so asking for an interval never moves the point
/// (gam#398, gam#3421).
pub(super) fn posterior_mean(
    family: &dyn SurvivalFamily,
    with_uncertainty: bool,
    covariance_mode: InferenceCovarianceMode,
    band_level: Option<f64>,
) -> Result<SurvivalPredictResult, SurvivalPredictError> {
    let mut result = family.plugin()?;
    // The plug-in survival is published beside the posterior mean, so its curve is held to the
    // same domain as when it is published alone.
    refuse_decreasing_survival(&result)?;
    let conditional = covariance_mode == InferenceCovarianceMode::Conditional;
    let point = family.moments(
        InferenceCovarianceMode::Conditional,
        &result,
        band_level.filter(|_| conditional),
    )?;
    let corrected = if with_uncertainty && !conditional {
        Some(family.moments(covariance_mode, &result, band_level)?)
    } else {
        None
    };
    let uncertainty =
        with_uncertainty.then(|| (corrected.as_ref().unwrap_or(&point), covariance_mode));
    publish_survival_posterior_moments(&mut result, &point, uncertainty)?;
    Ok(result)
}

/// The posterior of one cell: moments of the survival `S` and the index `η`, the mean of the event
/// density `f = −dS/dt`, and the central interval of `S`, its mean twice when no band was asked for.
#[derive(Clone, Copy)]
pub(super) struct CellPosterior {
    pub(super) survival: PosteriorMoment,
    pub(super) density: f64,
    pub(super) eta: PosteriorMoment,
    pub(super) band: (f64, f64),
}

impl CellPosterior {
    /// At the time origin `S = 1` and `η` has no value whatever the coefficients.
    fn origin() -> Self {
        Self {
            survival: PosteriorMoment::point(1.0),
            density: 0.0,
            eta: PosteriorMoment::EMPTY,
            band: (1.0, 1.0),
        }
    }
}

/// The posterior moments of a family whose cells each have a law of few dimensions.
///
/// `chunk` prepares a range of rows. `cell(chunk, row, time, band_level)` integrates one cell, at the
/// column `time` of the reported grid, or at the row's own exit time without one.
pub(super) fn integrate_cells<C, T: Sync>(
    plugin: &SurvivalPredictResult,
    reported: &ReportedTimes<T>,
    band_level: Option<f64>,
    chunk: impl Fn(Range<usize>) -> Result<C, SurvivalPredictError> + Sync,
    cell: impl Fn(&C, usize, Option<usize>, Option<f64>) -> Result<CellPosterior, SurvivalPredictError>
    + Sync,
) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
    let (rows, columns) = plugin.survival.dim();
    let own_exit = matches!(reported, ReportedTimes::OwnExit(_));
    let parts = map_row_chunks(rows, ROW_CHUNK.div_ceil(columns), |range| {
        let (start, count) = (range.start, range.len());
        let chunk = chunk(range)?;
        (0..count)
            .map(|row| {
                let own = cell(&chunk, row, None, band_level.filter(|_| own_exit))?;
                let cells = reported
                    .cells(start + row)
                    .iter()
                    .map(|time| match time {
                        None => Ok(CellPosterior::origin()),
                        Some(_) if own_exit => Ok(own),
                        Some(time) => cell(&chunk, row, Some(time.column()), band_level),
                    })
                    .collect::<Result<Vec<_>, SurvivalPredictError>>()?;
                Ok((own.eta, cells))
            })
            .collect::<Result<Vec<_>, SurvivalPredictError>>()
    })?;
    let mut moments = SurvivalPosteriorMoments::zeros(rows, columns);
    let mut band = Array2::from_elem((rows, columns), (1.0, 1.0));
    for (row, (eta, cells)) in parts.into_iter().flat_map(|(_, part)| part).enumerate() {
        moments.eta[row] = eta;
        for (column, cell) in cells.into_iter().enumerate() {
            moments.survival[[row, column]] = cell.survival;
            moments.density_mean[[row, column]] = cell.density;
            band[[row, column]] = cell.band;
        }
    }
    moments.survival_band = band_level.map(|_| band);
    Ok(moments)
}

/// The posterior moments of a family whose cells are evaluated at every node of `law`.
///
/// `chunk` prepares a range of rows and `tables` a block of coefficient nodes on it.
/// `evaluate(chunk, tables, node, row, values)` writes `S` and the event density `f = −dS/dt` of
/// each reported column in turn, `1` and `0` at the origin. With `exit_index` it then writes the
/// linear predictor at the row's own exit time, whose moments are otherwise left to the caller.
pub(super) fn integrate_family<C: Sync, T: Send + Sync>(
    law: &CoefficientLaw,
    plugin: &SurvivalPredictResult,
    band_level: Option<f64>,
    exit_index: bool,
    chunk: impl Fn(Range<usize>) -> Result<C, SurvivalPredictError>,
    tables: impl Fn(&C, ArrayView2<'_, f64>) -> Result<T, String> + Sync,
    evaluate: impl Fn(&C, &T, usize, usize, &mut [f64]) + Sync,
) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
    integrate_family_along(
        law,
        plugin,
        band_level,
        exit_index,
        chunk,
        tables,
        |chunk: &C, tables: &T, node, row, values: &mut [f64], _: &mut NodeLaws| {
            evaluate(chunk, tables, node, row, values);
        },
    )
}

/// [`integrate_family`] with an `evaluate` that may give a cell its exact moments over the
/// coefficients a node stands for ([`CoefficientLaw::integrate_along`]).
pub(super) fn integrate_family_along<C: Sync, T: Send + Sync>(
    law: &CoefficientLaw,
    plugin: &SurvivalPredictResult,
    band_level: Option<f64>,
    exit_index: bool,
    chunk: impl Fn(Range<usize>) -> Result<C, SurvivalPredictError>,
    tables: impl Fn(&C, ArrayView2<'_, f64>) -> Result<T, String> + Sync,
    evaluate: impl Fn(&C, &T, usize, usize, &mut [f64], &mut NodeLaws) + Sync,
) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
    let (rows, columns) = plugin.survival.dim();
    let mut moments = SurvivalPosteriorMoments::zeros(rows, columns);
    let mut band = band_level.map(|_| Array2::from_elem((rows, columns), (1.0, 1.0)));
    // Of the density only the mean is published, as the numerator of the hazard.
    let mut scales = [FunctionalScale::Bounded, FunctionalScale::Unbounded].repeat(columns);
    if exit_index {
        scales.push(FunctionalScale::Unbounded);
    }
    let functionals = Functionals {
        scales,
        banded: if band_level.is_some() {
            (0..columns).map(|column| 2 * column).collect()
        } else {
            Vec::new()
        },
        level: band_level.unwrap_or(0.5),
        sums: Vec::new(),
    };
    let size = NODE_CHUNK_FUNCTIONALS.div_ceil(functionals.scales.len());
    for start in (0..rows).step_by(size) {
        let end = (start + size).min(rows);
        let prepared = chunk(start..end)?;
        let integrated = law.integrate_along(
            end - start,
            &functionals,
            &|nodes| tables(&prepared, nodes),
            &|tables: &T, node, row, values, laws| {
                evaluate(&prepared, tables, node, row, values, laws);
            },
        )?;
        for (row, integrated) in (start..end).zip(integrated) {
            for column in 0..columns {
                moments.survival[[row, column]] = integrated.moments[2 * column];
                moments.density_mean[[row, column]] = integrated.moments[2 * column + 1].mean();
                if let (Some(band), Some(&cell)) = (band.as_mut(), integrated.bands.get(column)) {
                    band[[row, column]] = cell;
                }
            }
            if let Some(&index) = integrated.moments.get(2 * columns) {
                moments.eta[row] = index;
            }
        }
    }
    moments.survival_band = band;
    Ok(moments)
}
