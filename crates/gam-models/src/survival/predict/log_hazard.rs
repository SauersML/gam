//! Transformation (Royston-Parmar) and Weibull survival, with one cause or several.
//!
//! The log cumulative hazard of cause `k` at time `t` for row `x` is linear in the coefficients:
//!
//! ```text
//! w_k(t, x) = log H_k = T(t)·β_time,k + o(t) + x·β_cov,k + offset,
//! w_k'(t)   = d w_k/dt = T'(t)·β_time,k + o'(t),
//! ```
//!
//! where `T` holds the time basis and any baseline time wiggle and `o` is the parametric baseline.
//! Every surface follows from `(w, w')`: `H = e^w`, `S = e^{-H}`, `h = H·w'`, and with several
//! causes the cumulative incidence `∫ h_k·exp(−Σ_j H_j) dt`. The time rows are the same for every
//! row of data, so they are built once per grid, and no surface needs a whole prediction to be
//! repeated at another coefficient vector.
//!
//! Under a normal coefficient posterior `(w, w')` is exactly bivariate normal at each cell, and the
//! single-cause surfaces have closed forms ([`IndexLaw`]). Everything else, which is a truncated
//! posterior and every functional of the whole curve, integrates over [`CoefficientLaw`]'s nodes
//! (gam#3575, gam#3560).

use std::ops::Range;

use ndarray::{ArrayView1, Axis, concatenate};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use super::*;
use crate::coefficient_law::{CoefficientLaw, FunctionalScale, Functionals, IntegratedRow};
use crate::survival::construction::SurvivalTimeBasisConfig;
use gam_solve::model_types::InferenceCovarianceMode;
use gam_solve::quadrature::{
    QuadratureContext, lognormal_laplace_unit_log_term_shared, normal_expectation_nd_adaptive_result,
};

/// Rows a plug-in or closed-form pass takes together.
const ROW_CHUNK: usize = 512;

/// Functionals a node pass takes together. A banded one keeps its value at every node, so this is
/// what bounds the memory of a band.
const NODE_CHUNK_FUNCTIONALS: usize = 512;

/// Gauss-Legendre points per panel of the cumulative-incidence integral. A panel is at most one
/// octave of time and holds no time-basis knot, so the integrand is analytic on it.
const INCIDENCE_POINTS: usize = 5;

/// Octaves below the first requested time that the cumulative-incidence integral resolves. The
/// hazard before them enters by its cumulative total, whose split between the causes is exact to
/// first order in it.
const INCIDENCE_ORIGIN_OCTAVES: i32 = 10;

/// The time-dependent part of `(w, w')` at a set of times, one row per time.
struct TimeRows {
    level: Array2<f64>,
    rate: Array2<f64>,
    level_offset: Array1<f64>,
    rate_offset: Array1<f64>,
}

/// The saved time basis, its anchor, the parametric baseline and any baseline time wiggle.
struct TimeDesign {
    basis: SurvivalTimeBasisConfig,
    anchor: Option<Array1<f64>>,
    baseline: SurvivalBaselineConfig,
    likelihood_mode: SurvivalLikelihoodMode,
    /// Knots, degree and width of the baseline time wiggle.
    wiggle: Option<(Array1<f64>, usize, usize)>,
    width: usize,
    /// Times where the basis changes polynomial piece, ascending.
    breaks: Vec<f64>,
}

impl TimeDesign {
    fn of_model(
        model: &SavedModel,
        likelihood_mode: SurvivalLikelihoodMode,
        wiggle: Option<(Array1<f64>, usize, usize)>,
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
        if likelihood_mode != SurvivalLikelihoodMode::Weibull && wiggle.is_none() {
            require_structural_survival_time_basis(&probe.basisname, "saved survival prediction")?;
        }
        // The fit centers every time design at its anchor, so the saved coefficients are those of
        // the centered design (gam#2705).
        let anchor = if probe.x_exit_time.ncols() > 0 {
            let time = model
                .survival_time_anchor
                .ok_or_else(|| "saved survival model missing survival_time_anchor".to_string())?;
            Some(evaluate_survival_time_basis_row(time, &basis)?)
        } else {
            None
        };
        // A Weibull fit without a time wiggle carries its whole baseline in the coefficient of the
        // centered `log t` column. The scale and shape saved beside it restate that baseline for
        // reporting; as an offset they would count it twice (gam#897).
        let baseline = if likelihood_mode == SurvivalLikelihoodMode::Weibull && wiggle.is_none() {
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
        let mut breaks: Vec<f64> = match &basis {
            SurvivalTimeBasisConfig::None | SurvivalTimeBasisConfig::Linear => Vec::new(),
            SurvivalTimeBasisConfig::BSpline { knots, .. }
            | SurvivalTimeBasisConfig::ISpline { knots, .. } => {
                knots.iter().map(|knot| knot.exp()).collect()
            }
        };
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
        let width = probe.x_exit_time.ncols() + wiggle.as_ref().map_or(0, |(_, _, width)| *width);
        Ok(Self {
            basis,
            anchor,
            baseline,
            likelihood_mode,
            wiggle,
            width,
            breaks,
        })
    }

    /// The rows at strictly positive `times`.
    fn rows(&self, times: &[f64]) -> Result<TimeRows, SurvivalPredictError> {
        if times.is_empty() {
            return Ok(TimeRows {
                level: Array2::zeros((0, self.width)),
                rate: Array2::zeros((0, self.width)),
                level_offset: Array1::zeros(0),
                rate_offset: Array1::zeros(0),
            });
        }
        let times = Array1::from(times.to_vec());
        let mut build = build_survival_time_basis(&times, &times, self.basis.clone(), None)?;
        if let Some(anchor) = &self.anchor {
            center_survival_time_designs_at_anchor(
                &mut build.x_entry_time,
                &mut build.x_exit_time,
                anchor,
            )?;
        }
        let (_, level_offset, rate_offset) = build_survival_time_offsets_for_likelihood(
            &times,
            &times,
            &self.baseline,
            self.likelihood_mode,
            None,
        )?;
        let mut level = build.x_exit_time.to_dense();
        let mut rate = build.x_derivative_time.to_dense();
        if let Some((knots, degree, width)) = &self.wiggle {
            let value =
                monotone_wiggle_basis_with_derivative_order(level_offset.view(), knots, *degree, 0)?;
            let slope = build_survival_timewiggle_derivative_design(
                &level_offset,
                &rate_offset,
                knots,
                *degree,
            )?;
            if value.ncols() != *width || slope.ncols() != *width {
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "survival time wiggle design has {} columns but the saved wiggle has \
                         {width} coefficients",
                        value.ncols()
                    ),
                });
            }
            let join = |left: &Array2<f64>, right: &Array2<f64>| {
                concatenate(Axis(1), &[left.view(), right.view()])
                    .map_err(|error| format!("survival time wiggle layout: {error}"))
            };
            level = join(&level, &value)?;
            rate = join(&rate, &slope)?;
        }
        Ok(TimeRows {
            level,
            rate,
            level_offset,
            rate_offset,
        })
    }
}

/// The times a prediction reports, in the caller's order.
enum ReportedTimes {
    /// Every row at every grid time. A time at or before the origin has no time row: there
    /// `S = 1` and `H = h = 0` whatever the coefficients.
    Grid {
        times: Vec<f64>,
        /// Each grid time's row in `rows`.
        row_of: Vec<Option<usize>>,
        rows: TimeRows,
    },
    /// Every row at its own exit time.
    OwnExit,
}

/// `(w, w')` of a saved transformation or Weibull model on one prediction frame.
struct LogHazardModel<'a> {
    fit: &'a UnifiedFitResult,
    likelihood_mode: SurvivalLikelihoodMode,
    /// Each cause's coefficients in the joint vector: its time columns, then its covariates.
    blocks: Vec<Range<usize>>,
    time: TimeDesign,
    covariates: DesignMatrix,
    offset: Array1<f64>,
    exit: Vec<f64>,
    reported: ReportedTimes,
}

/// One chunk of data rows.
struct Chunk {
    rows: Range<usize>,
    covariates: Array2<f64>,
    offset: Array1<f64>,
    exit: TimeRows,
}

/// The number of causes a saved survival model was fitted with.
fn saved_cause_count(model: &SavedModel) -> usize {
    model.survival_cause_count.unwrap_or(1).max(1)
}

impl<'a> LogHazardModel<'a> {
    fn new(req: &SurvivalPredictRequest<'a>) -> Result<Self, SurvivalPredictError> {
        let model = req.model;
        let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
        if !matches!(
            likelihood_mode,
            SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull
        ) {
            return Err(SurvivalPredictError::UnsupportedConfiguration {
                reason: format!(
                    "log-cumulative-hazard prediction covers the transformation and weibull \
                     likelihoods; got {}",
                    survival_likelihood_modename(likelihood_mode)
                ),
            });
        }
        let fit = saved_fit_result(model)?;
        let causes = saved_cause_count(model);
        let (blocks, wiggle) = if causes == 1 {
            let wiggle = model
                .saved_baseline_time_wiggle()
                .map_err(|source| SurvivalPredictError::ModelPayload {
                    context: "saved survival model",
                    source,
                })?;
            (std::iter::once(0..fit.beta.len()).collect(), wiggle)
        } else {
            if fit.blocks.len() != causes {
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "saved competing-risks survival fit has {} coefficient blocks but \
                         {causes} causes",
                        fit.blocks.len()
                    ),
                });
            }
            let mut start = 0usize;
            let blocks = fit
                .blocks
                .iter()
                .map(|block| {
                    let range = start..start + block.beta.len();
                    start = range.end;
                    range
                })
                .collect::<Vec<_>>();
            let wiggles = saved_cause_specific_timewiggles(model, fit, causes)?;
            let first = wiggles.into_iter().next().flatten();
            (blocks, first)
        };
        let time = TimeDesign::of_model(
            model,
            likelihood_mode,
            wiggle.map(|wiggle| (Array1::from(wiggle.knots), wiggle.degree, wiggle.beta.len())),
        )?;

        let termspec = resolve_termspec_for_prediction(
            &model.resolved_termspec,
            req.training_headers,
            req.col_map,
            "resolved_termspec",
        )?;
        // Covariates outside the training range are clipped to it before the bases are built; the
        // times are read from the caller's own frame.
        let clipped = model.axis_clip_to_training_ranges(req.data, req.col_map);
        let design = build_term_collection_design(
            clipped.as_ref().map_or(req.data, |frame| frame.view()),
            &termspec,
        )
        .map_err(|error| format!("failed to build survival prediction design: {error}"))?;
        let n = req.data.nrows();
        if req.primary_offset.len() != n || req.noise_offset.len() != n {
            return Err(SurvivalPredictError::InvalidInput {
                reason: format!(
                    "survival prediction offset length mismatch: rows={n}, offset={}, \
                     noise_offset={}",
                    req.primary_offset.len(),
                    req.noise_offset.len()
                ),
            });
        }
        let offset = design
            .compose_offset(req.primary_offset.view(), "survival prediction covariate block")
            .map_err(|error| error.to_string())?;
        let columns = resolve_saved_survival_time_columns(model, req.col_map)?;
        let exit = (0..n)
            .into_par_iter()
            .map(|row| {
                normalize_survival_time_pair(
                    columns.row_entry_time(req.data, row),
                    req.data[[row, columns.exit_col]],
                    row,
                )
                .map(|(_, exit)| exit)
            })
            .collect::<Result<Vec<f64>, String>>()?;

        let width = time.width + design.design.ncols();
        for block in &blocks {
            if block.len() != width {
                let hint = stale_weibull_time_basis_hint(
                    if matches!(time.basis, SurvivalTimeBasisConfig::Linear) {
                        "linear"
                    } else {
                        ""
                    },
                    block.len() == width + 1,
                );
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "survival coefficient mismatch: a cause has {} coefficients but its \
                         design has {width} columns{hint}",
                        block.len()
                    ),
                });
            }
        }
        let reported = match req.time_grid {
            None => ReportedTimes::OwnExit,
            Some(grid) => {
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
                let row_of = grid
                    .iter()
                    .map(|&t| {
                        (t > 0.0).then(|| {
                            positive.push(t);
                            positive.len() - 1
                        })
                    })
                    .collect();
                ReportedTimes::Grid {
                    times: grid.to_vec(),
                    row_of,
                    rows: time.rows(&positive)?,
                }
            }
        };
        Ok(Self {
            fit,
            likelihood_mode,
            blocks,
            time,
            covariates: design.design,
            offset,
            exit,
            reported,
        })
    }

    fn rows(&self) -> usize {
        self.exit.len()
    }

    /// Reported time columns.
    fn columns(&self) -> usize {
        match &self.reported {
            ReportedTimes::Grid { times, .. } => times.len(),
            ReportedTimes::OwnExit => 1,
        }
    }

    fn times(&self) -> Vec<f64> {
        match &self.reported {
            ReportedTimes::Grid { times, .. } => times.clone(),
            ReportedTimes::OwnExit => self.exit.clone(),
        }
    }

    fn chunk(&self, rows: Range<usize>) -> Result<Chunk, SurvivalPredictError> {
        Ok(Chunk {
            covariates: self
                .covariates
                .try_row_chunk(rows.clone())
                .map_err(|error| format!("survival prediction covariate rows: {error}"))?,
            offset: self.offset.slice(s![rows.clone()]).to_owned(),
            exit: self.time.rows(&self.exit[rows.clone()])?,
            rows,
        })
    }

    /// `f` over every chunk of at most `size` rows, in parallel, in row order.
    fn map_chunks<T: Send>(
        &self,
        size: usize,
        f: impl Fn(Chunk) -> Result<T, SurvivalPredictError> + Sync,
    ) -> Result<Vec<(usize, T)>, SurvivalPredictError> {
        let n = self.rows();
        (0..n.div_ceil(size))
            .into_par_iter()
            .map(|index| {
                let start = index * size;
                Ok((start, f(self.chunk(start..(start + size).min(n))?)?))
            })
            .collect()
    }

    /// The time rows of the chunk's cells, and each reported column's index in them: `None` at the
    /// origin, and `Some(None)` where every data row has its own time row.
    fn cells<'c>(&'c self, chunk: &'c Chunk) -> (&'c TimeRows, Vec<Option<TimeIndex>>) {
        match &self.reported {
            ReportedTimes::Grid { row_of, rows, .. } => (
                rows,
                row_of.iter().map(|row| row.map(TimeIndex::Shared)).collect(),
            ),
            ReportedTimes::OwnExit => (&chunk.exit, vec![Some(TimeIndex::OwnRow)]),
        }
    }

    fn split<'v>(
        &self,
        cause: usize,
        coefficients: &'v ArrayView1<'_, f64>,
    ) -> (ArrayView1<'v, f64>, ArrayView1<'v, f64>) {
        let block = &self.blocks[cause];
        let split = block.start + self.time.width;
        (
            coefficients.slice(s![block.start..split]),
            coefficients.slice(s![split..block.end]),
        )
    }

    /// `(w, w')` at one coefficient vector: the time part per time row and the covariate part per
    /// data row.
    fn index_parts(
        &self,
        cause: usize,
        coefficients: ArrayView1<'_, f64>,
        time: &TimeRows,
        chunk: &Chunk,
    ) -> IndexParts {
        let (time_beta, covariate_beta) = self.split(cause, &coefficients);
        IndexParts {
            level: time.level.dot(&time_beta) + &time.level_offset,
            rate: time.rate.dot(&time_beta) + &time.rate_offset,
            row: chunk.covariates.dot(&covariate_beta) + &chunk.offset,
        }
    }

    /// The linear predictor `w` at each row's own exit time.
    fn exit_index(&self, cause: usize, coefficients: ArrayView1<'_, f64>, chunk: &Chunk) -> Array1<f64> {
        let parts = self.index_parts(cause, coefficients, &chunk.exit, chunk);
        parts.level + &parts.row
    }

    /// The posterior variance of [`Self::exit_index`].
    fn exit_variance(&self, cause: usize, law: &CoefficientLaw, chunk: &Chunk) -> Array1<f64> {
        let block = self.blocks[cause].clone();
        let covariance = law.covariance().slice(s![block.clone(), block]);
        let split = self.time.width;
        let mut rows = Array2::<f64>::zeros((chunk.covariates.nrows(), covariance.nrows()));
        rows.slice_mut(s![.., ..split]).assign(&chunk.exit.level);
        rows.slice_mut(s![.., split..]).assign(&chunk.covariates);
        row_dots(&rows.dot(&covariance), &rows).mapv_into(|variance| variance.max(0.0))
    }

    /// The exact normal law of `(w, w')` in every cell of the chunk under a normal coefficient
    /// posterior, `rows × time rows`, or `rows × 1` where every data row has its own time row.
    fn index_laws(
        &self,
        cause: usize,
        law: &CoefficientLaw,
        time: &TimeRows,
        own_row: bool,
        chunk: &Chunk,
    ) -> Array2<IndexLaw> {
        let parts = self.index_parts(cause, law.mean().view(), time, chunk);
        let block = &self.blocks[cause];
        let split = block.start + self.time.width;
        let covariance = law.covariance();
        let time_block = covariance.slice(s![block.start..split, block.start..split]);
        let cross_block = covariance.slice(s![block.start..split, split..block.end]);
        let covariate_block = covariance.slice(s![split..block.end, split..block.end]);
        let level_v = time.level.dot(&time_block);
        let level_variance = row_dots(&level_v, &time.level);
        let level_rate = row_dots(&level_v, &time.rate);
        let rate_variance = row_dots(&time.rate.dot(&time_block), &time.rate);
        let row_variance = row_dots(&chunk.covariates.dot(&covariate_block), &chunk.covariates);
        // Time row × data row, or data row × 1.
        let cross = |time_rows: &Array2<f64>| {
            let projected = time_rows.dot(&cross_block);
            if own_row {
                row_dots(&projected, &chunk.covariates).insert_axis(Axis(1))
            } else {
                projected.dot(&chunk.covariates.t()).reversed_axes()
            }
        };
        let level_cross = cross(&time.level);
        let rate_cross = cross(&time.rate);
        Array2::from_shape_fn(level_cross.dim(), |(row, column)| {
            let t = if own_row { row } else { column };
            IndexLaw {
                mean: parts.level[t] + parts.row[row],
                rate: parts.rate[t],
                variance: (level_variance[t]
                    + 2.0 * level_cross[[row, column]]
                    + row_variance[row])
                    .max(0.0),
                covariance: level_rate[t] + rate_cross[[row, column]],
                rate_variance: rate_variance[t].max(0.0),
            }
        })
    }

    /// Node tables of the chunk: `e^{level}` and `w'` per node × time row, and `e^{row}` per node ×
    /// data row, so that a cell's cumulative hazard is one product.
    fn node_tables(
        &self,
        cause: usize,
        nodes: ArrayView2<'_, f64>,
        time: &TimeRows,
        chunk: &Chunk,
    ) -> NodeTables {
        let block = &self.blocks[cause];
        let split = block.start + self.time.width;
        let time_nodes = nodes.slice(s![.., block.start..split]);
        let covariate_nodes = nodes.slice(s![.., split..block.end]);
        let mut level = time_nodes.dot(&time.level.t());
        level += &time.level_offset;
        level.mapv_inplace(f64::exp);
        let mut rate = time_nodes.dot(&time.rate.t());
        rate += &time.rate_offset;
        let mut row = covariate_nodes.dot(&chunk.covariates.t());
        row += &chunk.offset;
        row.mapv_inplace(f64::exp);
        NodeTables { level, rate, row }
    }

    fn check_coefficients(&self) -> Result<(), SurvivalPredictError> {
        let total = self.blocks.last().map_or(0, |block| block.end);
        if total != self.fit.beta.len() {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "saved survival coefficient blocks total {total} entries, but the joint \
                     vector has {}",
                    self.fit.beta.len()
                ),
            });
        }
        Ok(())
    }

    /// The surfaces at the fit's own coefficients.
    fn plugin(&self) -> Result<Vec<CauseSurfaces>, SurvivalPredictError> {
        self.check_coefficients()?;
        let columns = self.columns();
        let causes = self.blocks.len();
        let chunks = self.map_chunks(ROW_CHUNK, |chunk| {
            let (time, cells) = self.cells(&chunk);
            (0..causes)
                .map(|cause| {
                    let parts = self.index_parts(cause, self.fit.beta.view(), time, &chunk);
                    let mut out = CauseSurfaces::origin(chunk.rows.len(), columns);
                    for row in 0..chunk.rows.len() {
                        for (column, cell) in cells.iter().enumerate() {
                            let Some(t) = cell.map(|cell| cell.of(row)) else {
                                continue;
                            };
                            let (cumulative, hazard) = royston_parmar_survival_hazard_components(
                                parts.level[t] + parts.row[row],
                                parts.rate[t],
                            )?;
                            out.cumulative_hazard[[row, column]] = cumulative;
                            out.hazard[[row, column]] = hazard;
                            out.survival[[row, column]] = (-cumulative).exp();
                        }
                    }
                    out.linear_predictor = self.exit_index(cause, self.fit.beta.view(), &chunk);
                    Ok(out)
                })
                .collect::<Result<Vec<_>, SurvivalPredictError>>()
        })?;
        let mut surfaces: Vec<CauseSurfaces> = (0..causes)
            .map(|_| CauseSurfaces::origin(self.rows(), columns))
            .collect();
        for (start, chunk) in chunks {
            for (whole, part) in surfaces.iter_mut().zip(chunk) {
                let rows = start..start + part.linear_predictor.len();
                whole.hazard.slice_mut(s![rows.clone(), ..]).assign(&part.hazard);
                whole.survival.slice_mut(s![rows.clone(), ..]).assign(&part.survival);
                whole
                    .cumulative_hazard
                    .slice_mut(s![rows.clone(), ..])
                    .assign(&part.cumulative_hazard);
                whole.linear_predictor.slice_mut(s![rows]).assign(&part.linear_predictor);
            }
        }
        Ok(surfaces)
    }

    /// [`Self::plugin`] of a model with one cause.
    fn single_event_plugin(&self) -> Result<CauseSurfaces, SurvivalPredictError> {
        let mut surfaces = self.plugin()?;
        match (surfaces.pop(), surfaces.is_empty()) {
            (Some(only), true) => Ok(only),
            _ => Err(SurvivalPredictError::UnsupportedConfiguration {
                reason: format!(
                    "a single-event survival prediction needs a model with one cause; this one has \
                     {}. Predict its competing risks instead",
                    self.blocks.len()
                ),
            }),
        }
    }

    fn single_event_result(&self, surfaces: CauseSurfaces) -> SurvivalPredictResult {
        SurvivalPredictResult {
            times: self.times(),
            hazard: surfaces.hazard,
            survival: surfaces.survival,
            cumulative_hazard: surfaces.cumulative_hazard,
            linear_predictor: surfaces.linear_predictor,
            likelihood_mode: self.likelihood_mode,
            survival_se: None,
            eta_se: None,
            covariance_source: None,
            survival_plugin: None,
            survival_lower: None,
            survival_upper: None,
        }
    }

    /// The single-cause posterior moments, and the central survival band at `band_level`, of every
    /// cell under `law`.
    fn single_event_moments(
        &self,
        law: &CoefficientLaw,
        plugin: &CauseSurfaces,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
        self.check_coefficients()?;
        let columns = self.columns();
        let mut moments = SurvivalPosteriorMoments::zeros(self.rows(), columns);
        moments.survival.fill(PosteriorMoment::point(1.0));
        // Only whether the hazard is zero is read, where the survival itself underflows.
        moments.hazard_mean.assign(&plugin.hazard);
        let mut band = band_level.map(|_| Array2::from_elem((self.rows(), columns), (1.0, 1.0)));
        let eta = self.map_chunks(ROW_CHUNK, |chunk| {
            Ok((
                self.exit_index(0, law.mean().view(), &chunk),
                self.exit_variance(0, law, &chunk),
            ))
        })?;
        for (start, (mean, variance)) in eta {
            for (row, (&mean, &variance)) in mean.iter().zip(&variance).enumerate() {
                moments.eta[start + row] = PosteriorMoment::from_mean_variance(mean, variance);
            }
        }
        let mut publish = |row: usize, column: usize, cell: SurvivalCell| {
            moments.survival[[row, column]] = cell.survival;
            moments.density_mean[[row, column]] = cell.density;
            if let Some(band) = band.as_mut() {
                band[[row, column]] = cell.band;
            }
        };
        if law.is_normal() {
            let z = band_level
                .map(|level| gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level))
                .transpose()?;
            let chunks = self.map_chunks(ROW_CHUNK, |chunk| {
                let context = QuadratureContext::new();
                let (time, cells) = self.cells(&chunk);
                let own_row = matches!(self.reported, ReportedTimes::OwnExit);
                let laws = self.index_laws(0, law, time, own_row, &chunk);
                let mut out = Vec::with_capacity(chunk.rows.len() * columns);
                for row in 0..chunk.rows.len() {
                    for (column, cell) in cells.iter().enumerate() {
                        let Some(cell) = cell else { continue };
                        let index = &laws[[row, cell.column()]];
                        out.push((
                            row,
                            column,
                            SurvivalCell {
                                survival: index.survival(&context)?,
                                density: index.event_density(&context),
                                band: z.map_or((0.0, 0.0), |z| index.survival_interval(z)),
                            },
                        ));
                    }
                }
                Ok(out)
            })?;
            for (start, cells) in chunks {
                for (row, column, cell) in cells {
                    publish(start + row, column, cell);
                }
            }
        } else {
            let functionals = Functionals {
                scales: vec![FunctionalScale::Bounded; 2 * columns],
                banded: if band_level.is_some() {
                    (0..columns).map(|column| 2 * column).collect()
                } else {
                    Vec::new()
                },
                level: band_level.unwrap_or(0.5),
            };
            let size = NODE_CHUNK_FUNCTIONALS.div_ceil(2 * columns);
            for start in (0..self.rows()).step_by(size) {
                let chunk = self.chunk(start..(start + size).min(self.rows()))?;
                let (time, cells) = self.cells(&chunk);
                let integrated = law.integrate(
                    chunk.rows.len(),
                    &functionals,
                    &|nodes| Ok(self.node_tables(0, nodes, time, &chunk)),
                    &|tables: &NodeTables, node, row, values| {
                        for (column, cell) in cells.iter().enumerate() {
                            let (cumulative, hazard) = match cell.map(|cell| cell.of(row)) {
                                None => (0.0, 0.0),
                                Some(t) => tables.hazards(node, t, row),
                            };
                            let survival = (-cumulative).exp();
                            values[2 * column] = survival;
                            values[2 * column + 1] =
                                if survival == 0.0 { 0.0 } else { survival * hazard };
                        }
                    },
                )?;
                for (row, integrated) in integrated.into_iter().enumerate() {
                    for (column, cell) in cells.iter().enumerate() {
                        if cell.is_some() {
                            publish(
                                start + row,
                                column,
                                SurvivalCell {
                                    survival: integrated.moments[2 * column],
                                    density: integrated.moments[2 * column + 1].mean(),
                                    band: integrated
                                        .bands
                                        .get(column)
                                        .copied()
                                        .unwrap_or((0.0, 0.0)),
                                },
                            );
                        }
                    }
                }
            }
        }
        moments.survival_band = band;
        Ok(moments)
    }

    /// The incidence rule of the reported times: one for a grid, and one per row otherwise.
    fn incidence_rule(&self, row: Option<usize>) -> Result<IncidenceRule, SurvivalPredictError> {
        match (&self.reported, row) {
            (ReportedTimes::Grid { times, .. }, _) => IncidenceRule::new(&self.time, times),
            (ReportedTimes::OwnExit, Some(row)) => {
                IncidenceRule::new(&self.time, &self.exit[row..row + 1])
            }
            (ReportedTimes::OwnExit, None) => Err(SurvivalPredictError::from(
                "internal error: an incidence rule at the rows' own exits needs its row".to_string(),
            )),
        }
    }

    /// `f` over groups of rows that share one incidence rule: `size` rows of a time grid at a
    /// time, or each row by itself, in parallel, at the rows' own exits.
    fn for_incidence_groups<T: Send>(
        &self,
        size: usize,
        f: impl Fn(&IncidenceRule, &Chunk) -> Result<T, SurvivalPredictError> + Sync,
    ) -> Result<Vec<(usize, T)>, SurvivalPredictError> {
        match &self.reported {
            ReportedTimes::Grid { .. } => {
                let rule = self.incidence_rule(None)?;
                (0..self.rows())
                    .step_by(size)
                    .map(|start| {
                        let chunk = self.chunk(start..(start + size).min(self.rows()))?;
                        Ok((start, f(&rule, &chunk)?))
                    })
                    .collect()
            }
            ReportedTimes::OwnExit => (0..self.rows())
                .into_par_iter()
                .map(|row| Ok((row, f(&self.incidence_rule(Some(row))?, &self.chunk(row..row + 1)?)?)))
                .collect(),
        }
    }

    /// The cumulative incidence of every cause and the overall survival at the fit's own
    /// coefficients.
    fn plugin_incidence(
        &self,
    ) -> Result<(Vec<Array2<f64>>, Array2<f64>), SurvivalPredictError> {
        let causes = self.blocks.len();
        let columns = self.columns();
        let nodes = self.fit.beta.view().insert_axis(Axis(0));
        let groups = self.for_incidence_groups(ROW_CHUNK, |rule, chunk| {
            let tables: Vec<NodeTables> = (0..causes)
                .map(|cause| self.node_tables(cause, nodes, &rule.time, chunk))
                .collect();
            Ok((0..chunk.rows.len())
                .into_par_iter()
                .map(|row| {
                    let mut values = vec![0.0_f64; columns * (causes + 1)];
                    rule.evaluate(&tables, 0, row, &mut values);
                    values
                })
                .collect::<Vec<_>>())
        })?;
        let mut incidence = vec![Array2::<f64>::zeros((self.rows(), columns)); causes];
        let mut overall = Array2::<f64>::zeros((self.rows(), columns));
        for (start, rows) in groups {
            for (row, values) in rows.into_iter().enumerate() {
                for column in 0..columns {
                    let cell = &values[column * (causes + 1)..];
                    overall[[start + row, column]] = cell[0];
                    for cause in 0..causes {
                        incidence[cause][[start + row, column]] = cell[1 + cause];
                    }
                }
            }
        }
        Ok((incidence, overall))
    }

    /// The posterior moments, and the central bands at `band_level`, of every competing-risks
    /// surface under `law`.
    fn competing_risks_moments(
        &self,
        law: &CoefficientLaw,
        band_level: Option<f64>,
    ) -> Result<CompetingRisksMoments, SurvivalPredictError> {
        self.check_coefficients()?;
        let causes = self.blocks.len();
        let columns = self.columns();
        let mut out = CompetingRisksMoments::origin(causes, self.rows(), columns, band_level);
        for cause in 0..causes {
            let eta = self.map_chunks(ROW_CHUNK, |chunk| {
                Ok((
                    self.exit_index(cause, law.mean().view(), &chunk),
                    self.exit_variance(cause, law, &chunk),
                ))
            })?;
            for (start, (mean, variance)) in eta {
                for (row, (&mean, &variance)) in mean.iter().zip(&variance).enumerate() {
                    out.linear_predictor[cause][start + row] =
                        PosteriorMoment::from_mean_variance(mean, variance);
                }
            }
        }

        // The surfaces of one cause at one time. Under a normal law they are closed forms; the
        // hazard's band is the one that is not.
        if law.is_normal() {
            let z = band_level
                .map(|level| gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level))
                .transpose()?;
            for cause in 0..causes {
                let chunks = self.map_chunks(ROW_CHUNK, |chunk| {
                    let context = QuadratureContext::new();
                    let (time, cells) = self.cells(&chunk);
                    let own_row = matches!(self.reported, ReportedTimes::OwnExit);
                    let laws = self.index_laws(cause, law, time, own_row, &chunk);
                    let mut cells_out = Vec::with_capacity(chunk.rows.len() * columns);
                    for row in 0..chunk.rows.len() {
                        for (column, cell) in cells.iter().enumerate() {
                            let Some(cell) = cell else { continue };
                            let index = &laws[[row, cell.column()]];
                            cells_out.push((
                                row,
                                column,
                                index.survival(&context)?,
                                index.cumulative_hazard(),
                                index.hazard(),
                                z.map(|z| index.cumulative_hazard_interval(z)),
                            ));
                        }
                    }
                    Ok(cells_out)
                })?;
                for (start, cells) in chunks {
                    for (row, column, survival, cumulative, hazard, band) in cells {
                        let cell = [start + row, column];
                        out.survival[cause][cell] = survival;
                        out.cumulative_hazard[cause][cell] = cumulative;
                        out.hazard[cause][cell] = hazard;
                        if let (Some(bands), Some(band)) = (out.bands.as_mut(), band) {
                            bands.set_cumulative_hazard(cause, cell, band);
                        }
                    }
                }
            }
        }

        // Per reported time: the overall survival, then each cause's incidence, hazard, survival
        // and cumulative hazard, the last three only where no closed form has them.
        let with_hazard = band_level.is_some() || !law.is_normal();
        let with_marginals = !law.is_normal();
        let stride = 1
            + causes
            + if with_hazard { causes } else { 0 }
            + if with_marginals { 2 * causes } else { 0 };
        let hazard_at = |cause: usize| 1 + causes + cause;
        let survival_at = |cause: usize| 1 + 2 * causes + cause;
        let cumulative_at = |cause: usize| 1 + 3 * causes + cause;
        let unbounded: Vec<usize> = (0..causes)
            .flat_map(|cause| [hazard_at(cause), cumulative_at(cause)])
            .collect();
        let functionals = Functionals {
            scales: (0..stride * columns)
                .map(|functional| {
                    if unbounded.contains(&(functional % stride)) {
                        FunctionalScale::Unbounded
                    } else {
                        FunctionalScale::Bounded
                    }
                })
                .collect(),
            banded: if band_level.is_some() {
                (0..stride * columns)
                    .filter(|functional| {
                        !(with_marginals
                            && (0..causes).any(|cause| functional % stride == survival_at(cause)))
                    })
                    .collect()
            } else {
                Vec::new()
            },
            level: band_level.unwrap_or(0.5),
        };
        let size = NODE_CHUNK_FUNCTIONALS.div_ceil(stride * columns);
        let groups = self.for_incidence_groups(size, |rule, chunk| {
            law.integrate(
                chunk.rows.len(),
                &functionals,
                &|nodes| {
                    Ok((0..causes)
                        .map(|cause| self.node_tables(cause, nodes, &rule.time, chunk))
                        .collect::<Vec<_>>())
                },
                &|tables: &Vec<NodeTables>, node, row, values| {
                    let mut curve = vec![0.0_f64; columns * (causes + 1)];
                    rule.evaluate(tables, node, row, &mut curve);
                    for (column, cell) in values.chunks_exact_mut(stride).enumerate() {
                        cell[..=causes]
                            .copy_from_slice(&curve[column * (causes + 1)..][..=causes]);
                        if !with_hazard {
                            continue;
                        }
                        for (cause, tables) in tables.iter().enumerate() {
                            let (cumulative, hazard) = match rule.reported[column] {
                                None => (0.0, 0.0),
                                Some(t) => tables.hazards(node, t, row),
                            };
                            cell[hazard_at(cause)] = hazard;
                            if with_marginals {
                                cell[survival_at(cause)] = (-cumulative).exp();
                                cell[cumulative_at(cause)] = cumulative;
                            }
                        }
                    }
                },
            )
            .map_err(SurvivalPredictError::from)
        })?;
        for (start, rows) in groups {
            for (row, integrated) in rows.into_iter().enumerate() {
                let IntegratedRow { moments, bands } = integrated;
                let mut band_of = vec![None; stride * columns];
                for (&functional, band) in functionals.banded.iter().zip(bands) {
                    band_of[functional] = Some(band);
                }
                for column in 0..columns {
                    let cell = [start + row, column];
                    let base = column * stride;
                    out.overall_survival[cell] = moments[base];
                    for cause in 0..causes {
                        out.incidence[cause][cell] = moments[base + 1 + cause];
                        if with_marginals {
                            out.hazard[cause][cell] = moments[base + hazard_at(cause)];
                            out.survival[cause][cell] = moments[base + survival_at(cause)];
                            out.cumulative_hazard[cause][cell] =
                                moments[base + cumulative_at(cause)];
                        }
                    }
                    let Some(bands) = out.bands.as_mut() else {
                        continue;
                    };
                    if let Some(band) = band_of[base] {
                        (bands.overall_survival_lower[cell], bands.overall_survival_upper[cell]) =
                            band;
                    }
                    for cause in 0..causes {
                        if let Some(band) = band_of[base + 1 + cause] {
                            (bands.cif_lower[cause][cell], bands.cif_upper[cause][cell]) = band;
                        }
                        if let Some(band) = band_of[base + hazard_at(cause)] {
                            (bands.hazard_lower[cause][cell], bands.hazard_upper[cause][cell]) =
                                band;
                        }
                        if with_marginals && let Some(band) = band_of[base + cumulative_at(cause)] {
                            bands.set_cumulative_hazard(cause, cell, band);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Which time row a cell reads.
#[derive(Clone, Copy)]
enum TimeIndex {
    /// The same one for every data row.
    Shared(usize),
    /// The data row's own.
    OwnRow,
}

impl TimeIndex {
    fn of(self, row: usize) -> usize {
        match self {
            Self::Shared(index) => index,
            Self::OwnRow => row,
        }
    }

    /// The column of [`LogHazardModel::index_laws`] that holds the cell.
    fn column(self) -> usize {
        match self {
            Self::Shared(index) => index,
            Self::OwnRow => 0,
        }
    }
}

struct IndexParts {
    level: Array1<f64>,
    rate: Array1<f64>,
    row: Array1<f64>,
}

/// `Σ_j left[[i, j]]·right[[i, j]]` for each row `i`.
fn row_dots(left: &Array2<f64>, right: &Array2<f64>) -> Array1<f64> {
    left.outer_iter().zip(right.outer_iter()).map(|(left, right)| left.dot(&right)).collect()
}

/// One cause at a block of coefficient nodes.
struct NodeTables {
    /// `e^{level}`, node × time row.
    level: Array2<f64>,
    /// `w'`, node × time row.
    rate: Array2<f64>,
    /// `e^{row}`, node × data row.
    row: Array2<f64>,
}

impl NodeTables {
    /// `(H, h)` of one cell. A flat stretch has no hazard, however large its cumulative hazard.
    #[inline]
    fn hazards(&self, node: usize, time: usize, row: usize) -> (f64, f64) {
        let cumulative = self.level[[node, time]] * self.row[[node, row]];
        let rate = self.rate[[node, time]];
        (cumulative, if rate == 0.0 { 0.0 } else { cumulative * rate })
    }
}

/// The surfaces of one cause at one coefficient vector, rows × reported times.
struct CauseSurfaces {
    hazard: Array2<f64>,
    survival: Array2<f64>,
    cumulative_hazard: Array2<f64>,
    linear_predictor: Array1<f64>,
}

impl CauseSurfaces {
    fn origin(rows: usize, columns: usize) -> Self {
        Self {
            hazard: Array2::zeros((rows, columns)),
            survival: Array2::ones((rows, columns)),
            cumulative_hazard: Array2::zeros((rows, columns)),
            linear_predictor: Array1::zeros(rows),
        }
    }
}

struct SurvivalCell {
    survival: PosteriorMoment,
    density: f64,
    band: (f64, f64),
}

/// The bivariate normal law of `(w, w')` in one cell, and the closed forms of the surfaces over it.
struct IndexLaw {
    mean: f64,
    rate: f64,
    variance: f64,
    covariance: f64,
    rate_variance: f64,
}

impl IndexLaw {
    /// `E[S]` from the lognormal Laplace transform, and `Var[S]` as a centred Gauss-Hermite sum.
    fn survival(&self, context: &QuadratureContext) -> Result<PosteriorMoment, SurvivalPredictError> {
        let sd = self.variance.sqrt();
        let mean = lognormal_laplace_unit_log_term_shared(context, self.mean, sd).0.exp();
        let spread: PosteriorMoment = normal_expectation_nd_adaptive_result::<1, _, _, String>(
            context,
            [self.mean],
            [[self.variance]],
            usize::MAX,
            |w| Ok(PosteriorMoment::point((-w[0].exp()).exp())),
        )?;
        Ok(PosteriorMoment::from_mean_variance(mean, spread.variance()))
    }

    /// `E[S·h] = E[w'·g(w)]` with `g(w) = e^{w − e^w}`, which is `−dE[S]/dt`.
    ///
    /// `w'` given `w` has mean `rate + (covariance/variance)(w − mean)`, and by Stein's identity
    /// `E[(w − mean)·g(w)] = variance·E[g'(w)]` with `g' = g − e^{2w − e^w}`. Tilting the normal
    /// law by `e^{jw}` moves its mean by `j·variance`, so both expectations are Laplace transforms.
    fn event_density(&self, context: &QuadratureContext) -> f64 {
        let sd = self.variance.sqrt();
        let tilted = |power: f64| {
            let log_survival = lognormal_laplace_unit_log_term_shared(
                context,
                self.mean + power * self.variance,
                sd,
            )
            .0;
            (power * self.mean + 0.5 * power * power * self.variance + log_survival).exp()
        };
        let first = tilted(1.0);
        self.rate * first
            + if self.covariance == 0.0 {
                0.0
            } else {
                self.covariance * (first - tilted(2.0))
            }
    }

    /// `H = e^w` is lognormal.
    fn cumulative_hazard(&self) -> PosteriorMoment {
        let mean = (self.mean + 0.5 * self.variance).exp();
        PosteriorMoment::from_mean_variance(mean, mean * mean * self.variance.exp_m1())
    }

    /// `h = e^w·w'`, whose moments are those of `w'` under the tilted laws.
    fn hazard(&self) -> PosteriorMoment {
        let level = (self.mean + 0.5 * self.variance).exp();
        let once = self.rate + self.covariance;
        let twice = self.rate + 2.0 * self.covariance;
        let relative = self.variance.exp_m1() * twice * twice
            + self.variance.exp() * self.rate_variance
            + self.covariance * (once + twice);
        PosteriorMoment::from_mean_variance(level * once, level * level * relative.max(0.0))
    }

    fn cumulative_hazard_interval(&self, z: f64) -> (f64, f64) {
        let spread = z * self.variance.sqrt();
        ((self.mean - spread).exp(), (self.mean + spread).exp())
    }

    fn survival_interval(&self, z: f64) -> (f64, f64) {
        let (low, high) = self.cumulative_hazard_interval(z);
        ((-high).exp(), (-low).exp())
    }
}

/// The posterior moments of every competing-risks surface, cause × row × reported time.
struct CompetingRisksMoments {
    hazard: Vec<Array2<PosteriorMoment>>,
    survival: Vec<Array2<PosteriorMoment>>,
    cumulative_hazard: Vec<Array2<PosteriorMoment>>,
    incidence: Vec<Array2<PosteriorMoment>>,
    overall_survival: Array2<PosteriorMoment>,
    linear_predictor: Vec<Array1<PosteriorMoment>>,
    bands: Option<CompetingRisksBands>,
}

impl CompetingRisksMoments {
    /// Every subject alive and event-free, which is the state at the time origin.
    fn origin(causes: usize, rows: usize, columns: usize, band_level: Option<f64>) -> Self {
        let surfaces =
            |value: f64| vec![Array2::from_elem((rows, columns), PosteriorMoment::point(value)); causes];
        Self {
            hazard: surfaces(0.0),
            survival: surfaces(1.0),
            cumulative_hazard: surfaces(0.0),
            incidence: surfaces(0.0),
            overall_survival: Array2::from_elem((rows, columns), PosteriorMoment::point(1.0)),
            linear_predictor: vec![Array1::from_elem(rows, PosteriorMoment::point(0.0)); causes],
            bands: band_level.map(|_| CompetingRisksBands::origin(causes, rows, columns)),
        }
    }
}

/// The time-ordered integral `CIF_k(t) = ∫_0^t S(u) dH_k(u)`, `S = exp(−Σ_j H_j)`, on panels that
/// end at every reported time and every knot of the time basis.
///
/// Within a panel each cause's share is a Gauss-Legendre sum of its event density in `log t`. The
/// shares are then scaled to the panel's exact fall in overall survival, so the incidences and the
/// overall survival sum to one at every time.
struct IncidenceRule {
    /// Panel ends first, then the Gauss-Legendre points of each panel.
    time: TimeRows,
    ends: usize,
    /// Each point's weight in `t`.
    weight: Vec<f64>,
    /// The panel end at each reported time, `None` at the origin.
    reported: Vec<Option<usize>>,
}

impl IncidenceRule {
    fn new(design: &TimeDesign, times: &[f64]) -> Result<Self, SurvivalPredictError> {
        let mut ends: Vec<f64> = times.iter().copied().filter(|t| *t > 0.0).collect();
        ends.sort_by(f64::total_cmp);
        ends.dedup();
        if let (Some(&first), Some(&last)) = (ends.first(), ends.last()) {
            let start = first * 0.5_f64.powi(INCIDENCE_ORIGIN_OCTAVES);
            let mut marks = vec![start];
            marks.extend(design.breaks.iter().copied().filter(|t| *t > start && *t < last));
            marks.extend(&ends);
            marks.sort_by(f64::total_cmp);
            marks.dedup();
            ends = vec![start];
            for pair in marks.windows(2) {
                let octaves = (pair[1] / pair[0]).log2().ceil().max(1.0) as usize;
                let ratio = pair[1] / pair[0];
                ends.extend(
                    (1..octaves).map(|step| pair[0] * ratio.powf(step as f64 / octaves as f64)),
                );
                ends.push(pair[1]);
            }
            ends.dedup();
        }
        let (points, weights) = gam_math::special::gauss_legendre(INCIDENCE_POINTS);
        let mut all = ends.clone();
        let mut weight = Vec::with_capacity(ends.len().saturating_sub(1) * INCIDENCE_POINTS);
        for pair in ends.windows(2) {
            let (low, high) = (pair[0].ln(), pair[1].ln());
            let half = 0.5 * (high - low);
            for (point, node_weight) in points.iter().zip(&weights) {
                let t = (low + half * (1.0 + point)).exp();
                all.push(t);
                weight.push(node_weight * half * t);
            }
        }
        let reported = times
            .iter()
            .map(|t| {
                (*t > 0.0)
                    .then(|| ends.binary_search_by(|end| end.total_cmp(t)).ok())
                    .flatten()
            })
            .collect();
        Ok(Self {
            time: design.rows(&all)?,
            ends: ends.len(),
            weight,
            reported,
        })
    }

    /// At one node and data row: `[S, CIF_1, …, CIF_K]` for each reported time.
    fn evaluate(&self, tables: &[NodeTables], node: usize, row: usize, values: &mut [f64]) {
        let causes = tables.len();
        let stride = causes + 1;
        for cell in values.chunks_exact_mut(stride) {
            cell.fill(0.0);
            cell[0] = 1.0;
        }
        if self.ends == 0 {
            return;
        }
        let factor: Vec<f64> = tables.iter().map(|table| table.row[[node, row]]).collect();
        let level: Vec<ArrayView1<'_, f64>> =
            tables.iter().map(|table| table.level.row(node)).collect();
        let rate: Vec<ArrayView1<'_, f64>> =
            tables.iter().map(|table| table.rate.row(node)).collect();
        let total_at = |t: usize| (0..causes).map(|k| level[k][t] * factor[k]).sum::<f64>();
        // `(overall survival, incidence per cause)` at every panel end.
        let mut curve = vec![0.0_f64; self.ends * stride];
        let mut running = vec![0.0_f64; causes];
        let mut share = vec![0.0_f64; causes];
        let mut total = 0.0_f64;
        let mut survival = 1.0_f64;
        for end in 0..self.ends {
            let next_total = total_at(end);
            let fall = if survival == 0.0 {
                0.0
            } else {
                -survival * (total - next_total).exp_m1()
            };
            share.fill(0.0);
            if end > 0 {
                for point in (end - 1) * INCIDENCE_POINTS..end * INCIDENCE_POINTS {
                    let t = self.ends + point;
                    let scale = self.weight[point] * (-total_at(t)).exp();
                    if scale == 0.0 {
                        continue;
                    }
                    for cause in 0..causes {
                        share[cause] += scale * level[cause][t] * factor[cause] * rate[cause][t];
                    }
                }
            }
            let mut magnitude: f64 = share.iter().map(|value| value.abs()).sum();
            if !(magnitude > 0.0 && magnitude.is_finite()) {
                // No density resolved inside the panel: its whole fall follows the causes'
                // cumulative hazards, as it does before the first panel.
                for cause in 0..causes {
                    let before = if end == 0 { 0.0 } else { level[cause][end - 1] };
                    let rise = (level[cause][end] - before) * factor[cause];
                    share[cause] = if rise.is_finite() { rise } else { 0.0 };
                }
                magnitude = share.iter().map(|value| value.abs()).sum();
                let sum: f64 = share.iter().sum();
                if magnitude > 0.0 {
                    for value in &mut share {
                        *value += (fall - sum) * value.abs() / magnitude;
                    }
                } else {
                    share.fill(fall / causes as f64);
                }
            } else {
                let sum: f64 = share.iter().sum();
                for value in &mut share {
                    *value += (fall - sum) * value.abs() / magnitude;
                }
            }
            total = next_total;
            survival = (-total).exp();
            let cell = &mut curve[end * stride..(end + 1) * stride];
            cell[0] = survival;
            for cause in 0..causes {
                running[cause] += share[cause];
                cell[1 + cause] = running[cause];
            }
        }
        for (cell, end) in values.chunks_exact_mut(stride).zip(&self.reported) {
            if let Some(end) = end {
                cell.copy_from_slice(&curve[end * stride..(end + 1) * stride]);
            }
        }
    }
}

fn coefficient_law(
    fit: &UnifiedFitResult,
    mode: SurvivalPredictionCovarianceMode,
) -> Result<CoefficientLaw, SurvivalPredictError> {
    CoefficientLaw::of_fit(
        fit,
        match mode {
            SurvivalPredictionCovarianceMode::Conditional => InferenceCovarianceMode::Conditional,
            SurvivalPredictionCovarianceMode::SmoothingCorrected => {
                InferenceCovarianceMode::SmoothingCorrected
            }
        },
    )
    .map_err(|error| SurvivalPredictError::PosteriorCovariance {
        reason: error.to_string(),
    })
}

/// The single-event surfaces at the coefficients the model carries.
pub(super) fn log_hazard_coefficient_law(
    req: &SurvivalPredictRequest<'_>,
) -> Result<SurvivalPredictResult, SurvivalPredictError> {
    let model = LogHazardModel::new(req)?;
    let surfaces = model.single_event_plugin()?;
    Ok(model.single_event_result(surfaces))
}

/// The single-event posterior-mean prediction, with the posterior standard deviations when `req`
/// asks for them and the central survival band at `band_level`.
///
/// The point is always the conditional posterior's. `covariance_mode` selects only the law whose
/// spread and band are reported beside it, so asking for an interval never moves the point
/// (gam#398, gam#3421).
pub(super) fn log_hazard_posterior_mean(
    req: &SurvivalPredictRequest<'_>,
    covariance_mode: SurvivalPredictionCovarianceMode,
    band_level: Option<f64>,
) -> Result<SurvivalPredictResult, SurvivalPredictError> {
    let model = LogHazardModel::new(req)?;
    let plugin = model.single_event_plugin()?;
    let conditional = covariance_mode == SurvivalPredictionCovarianceMode::Conditional;
    let point = model.single_event_moments(
        &coefficient_law(model.fit, SurvivalPredictionCovarianceMode::Conditional)?,
        &plugin,
        band_level.filter(|_| conditional),
    )?;
    let corrected = if req.with_uncertainty && !conditional {
        Some(model.single_event_moments(
            &coefficient_law(model.fit, covariance_mode)?,
            &plugin,
            band_level,
        )?)
    } else {
        None
    };
    let mut result = model.single_event_result(plugin);
    // The plug-in survival is published beside the posterior mean, so its curve is held to the
    // same domain as when it is published alone.
    refuse_decreasing_survival(&result)?;
    let uncertainty = req
        .with_uncertainty
        .then(|| (corrected.as_ref().unwrap_or(&point), covariance_mode));
    publish_survival_posterior_moments(&mut result, &point, uncertainty)?;
    Ok(result)
}

/// The competing-risks prediction: the surfaces `req.estimand` names, with the posterior standard
/// deviations when `req` asks for them and the central bands at `band_level`.
pub(super) fn log_hazard_competing_risks(
    req: &SurvivalPredictRequest<'_>,
    covariance_mode: SurvivalPredictionCovarianceMode,
    band_level: Option<f64>,
) -> Result<CompetingRisksPredictResult, SurvivalPredictError> {
    let causes = saved_cause_count(req.model);
    if causes < 2 {
        return Err(SurvivalPredictError::MissingFitMetadata {
            reason: "competing-risks survival prediction requires a saved model with at least two \
                     causes"
                .to_string(),
        });
    }
    let endpoint_names = req
        .model
        .survival_endpoint_names
        .clone()
        .unwrap_or_else(|| (1..=causes).map(|cause| format!("cause_{cause}")).collect());
    if endpoint_names.len() != causes {
        return Err(SurvivalPredictError::IncompatibleSchema {
            reason: format!(
                "saved competing-risks survival endpoint_names has length {}, expected {causes}",
                endpoint_names.len()
            ),
        });
    }
    let model = LogHazardModel::new(req)?;
    let posterior_mean = req.estimand == SurvivalPredictEstimand::PosteriorMean;
    let conditional = covariance_mode == SurvivalPredictionCovarianceMode::Conditional;
    // One pass serves the point and its spread when both describe the conditional law.
    let point = if posterior_mean || (req.with_uncertainty && conditional) {
        Some(model.competing_risks_moments(
            &coefficient_law(model.fit, SurvivalPredictionCovarianceMode::Conditional)?,
            band_level.filter(|_| conditional),
        )?)
    } else {
        None
    };
    let corrected = if req.with_uncertainty && !conditional {
        Some(model.competing_risks_moments(
            &coefficient_law(model.fit, covariance_mode)?,
            band_level,
        )?)
    } else {
        None
    };
    let mut result = CompetingRisksPredictResult {
        times: model.times(),
        endpoint_names,
        hazard: Vec::new(),
        survival: Vec::new(),
        cumulative_hazard: Vec::new(),
        cif: Vec::new(),
        overall_survival: Array2::zeros((0, 0)),
        linear_predictor: Vec::new(),
        likelihood_mode: model.likelihood_mode,
        covariance_source: None,
        hazard_se: None,
        survival_se: None,
        cumulative_hazard_se: None,
        cif_se: None,
        overall_survival_se: None,
        eta_se: None,
        bands: None,
    };
    match (posterior_mean, &point) {
        (true, Some(point)) => {
            let means = |surfaces: &[Array2<PosteriorMoment>]| {
                surfaces.iter().map(posterior_moment_means).collect::<Vec<_>>()
            };
            result.hazard = means(&point.hazard);
            result.survival = means(&point.survival);
            result.cumulative_hazard = means(&point.cumulative_hazard);
            result.cif = means(&point.incidence);
            result.overall_survival = posterior_moment_means(&point.overall_survival);
            result.linear_predictor =
                point.linear_predictor.iter().map(posterior_moment_means).collect();
        }
        _ => {
            for surfaces in model.plugin()? {
                result.hazard.push(surfaces.hazard);
                result.survival.push(surfaces.survival);
                result.cumulative_hazard.push(surfaces.cumulative_hazard);
                result.linear_predictor.push(surfaces.linear_predictor);
            }
            (result.cif, result.overall_survival) = model.plugin_incidence()?;
        }
    }
    for (cause, hazard) in result.hazard.iter().enumerate() {
        if let Some(((row, time), hazard)) = hazard.indexed_iter().find(|(_, hazard)| **hazard < 0.0)
        {
            return Err(decreasing_survival_refusal(format!(
                "endpoint {cause} hazard dH/dt={hazard:.6e} < 0 at row {row}, time column {time}"
            )));
        }
    }
    if let Some(spread) = corrected.or(point).filter(|_| req.with_uncertainty) {
        let errors = |surfaces: &[Array2<PosteriorMoment>], label: &str| {
            surfaces
                .iter()
                .enumerate()
                .map(|(cause, moments)| {
                    posterior_standard_errors(
                        moments,
                        &format!("competing-risks {label} cause {}", cause + 1),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
        };
        result.hazard_se = Some(errors(&spread.hazard, "hazard")?);
        result.survival_se = Some(errors(&spread.survival, "survival")?);
        result.cumulative_hazard_se = Some(errors(&spread.cumulative_hazard, "cumulative hazard")?);
        result.cif_se = Some(errors(&spread.incidence, "cumulative incidence")?);
        result.overall_survival_se = Some(posterior_standard_errors(
            &spread.overall_survival,
            "competing-risks overall survival",
        )?);
        result.eta_se = Some(
            spread
                .linear_predictor
                .iter()
                .map(|moments| {
                    posterior_standard_errors(moments, "competing-risks linear predictor")
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
        result.bands = spread.bands;
        result.covariance_source = Some(covariance_mode);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Σ f(w)·φ(w)` over a fine uniform grid of the normal law, which converges faster than any
    /// power of the step for these smooth integrands.
    fn normal_mean(mean: f64, sd: f64, f: impl Fn(f64) -> f64) -> f64 {
        let steps = 40_000;
        let (low, high) = (-14.0_f64, 14.0_f64);
        let step = (high - low) / steps as f64;
        (0..=steps)
            .map(|i| {
                let z = low + step * i as f64;
                f(mean + sd * z) * (-0.5 * z * z).exp()
            })
            .sum::<f64>()
            * step
            / (2.0 * std::f64::consts::PI).sqrt()
    }

    #[test]
    fn index_law_closed_forms_match_direct_integration() {
        let context = QuadratureContext::new();
        for (mean, rate, variance, covariance, rate_variance) in [
            (-2.0, 0.8, 0.04, 0.01, 0.09),
            (0.3, 1.5, 0.6, -0.2, 0.3),
            (1.2, 0.4, 1.7, 0.5, 0.4),
        ] {
            let law = IndexLaw {
                mean,
                rate,
                variance,
                covariance,
                rate_variance,
            };
            let sd = f64::sqrt(variance);
            let slope = |w: f64| rate + covariance / variance * (w - mean);
            let residual = rate_variance - covariance * covariance / variance;
            let survival = |w: f64| (-w.exp()).exp();
            let expect = |f: &dyn Fn(f64) -> f64| normal_mean(mean, sd, f);
            let close = |label: &str, got: f64, want: f64, tolerance: f64| {
                assert!(
                    (got - want).abs() <= tolerance * want.abs(),
                    "{label} at variance {variance}: {got:e} against {want:e}"
                );
            };
            let mean_survival = expect(&survival);
            let moment = law.survival(&context).expect("survival moments");
            close("E[S]", moment.mean(), mean_survival, 1e-9);
            close(
                "Var[S]",
                moment.variance(),
                expect(&|w| (survival(w) - mean_survival).powi(2)),
                1e-3,
            );
            close(
                "E[f]",
                law.event_density(&context),
                expect(&|w| slope(w) * w.exp() * survival(w)),
                1e-9,
            );
            let mean_hazard = expect(&|w| slope(w) * w.exp());
            let hazard = law.hazard();
            close("E[h]", hazard.mean(), mean_hazard, 1e-10);
            close(
                "Var[h]",
                hazard.variance(),
                expect(&|w| (slope(w).powi(2) + residual) * (2.0 * w).exp()) - mean_hazard.powi(2),
                1e-8,
            );
            let mean_cumulative = expect(&f64::exp);
            close("E[H]", law.cumulative_hazard().mean(), mean_cumulative, 1e-10);
            close(
                "Var[H]",
                law.cumulative_hazard().variance(),
                expect(&|w| (2.0 * w).exp()) - mean_cumulative.powi(2),
                1e-8,
            );
        }
    }

    /// Two Weibull causes of very different shape, whose hazard ratio changes by orders of
    /// magnitude over the grid. The incidence is compared with a fine midpoint sum of
    /// `h_k·S`, and with the overall survival it must complete to one.
    #[test]
    fn incidence_rule_integrates_causes_of_different_shape() {
        let design = TimeDesign {
            basis: SurvivalTimeBasisConfig::Linear,
            anchor: None,
            baseline: SurvivalBaselineConfig {
                target: SurvivalBaselineTarget::Linear,
                scale: None,
                shape: None,
                rate: None,
                makeham: None,
            },
            likelihood_mode: SurvivalLikelihoodMode::Weibull,
            wiggle: None,
            width: 1,
            breaks: Vec::new(),
        };
        let shapes = [0.5, 4.0];
        let factors = [0.6, 0.05];
        let times = [0.0, 0.01, 0.7, 3.0, 8.0];
        let rule = IncidenceRule::new(&design, &times).expect("incidence rule");
        let tables: Vec<NodeTables> = shapes
            .iter()
            .zip(factors)
            .map(|(&shape, factor)| {
                let beta = Array1::from_elem(1, shape);
                NodeTables {
                    level: (rule.time.level.dot(&beta) + &rule.time.level_offset)
                        .mapv(f64::exp)
                        .insert_axis(Axis(0)),
                    rate: (rule.time.rate.dot(&beta) + &rule.time.rate_offset)
                        .insert_axis(Axis(0)),
                    row: Array2::from_elem((1, 1), factor),
                }
            })
            .collect();
        let mut values = vec![0.0; times.len() * 3];
        rule.evaluate(&tables, 0, 0, &mut values);
        assert_eq!(&values[..3], &[1.0, 0.0, 0.0]);
        let cumulative = |k: usize, t: f64| factors[k] * t.powf(shapes[k]);
        for (cell, &t) in values.chunks_exact(3).zip(&times).skip(1) {
            let overall = (-cumulative(0, t) - cumulative(1, t)).exp();
            assert!((cell[0] - overall).abs() <= 1e-14);
            assert!((cell.iter().sum::<f64>() - 1.0).abs() <= 1e-14);
            // In `v = √t` both densities are smooth at the origin.
            let steps = 200_000;
            let width = t.sqrt() / steps as f64;
            for k in 0..2 {
                let want: f64 = (0..steps)
                    .map(|i| {
                        let v = width * (i as f64 + 0.5);
                        let u = v * v;
                        let hazard = factors[k] * shapes[k] * u.powf(shapes[k] - 1.0);
                        hazard * (-cumulative(0, u) - cumulative(1, u)).exp() * 2.0 * v * width
                    })
                    .sum();
                assert!(
                    (cell[1 + k] - want).abs() <= 1e-6 * want.max(1e-6),
                    "cause {k} at {t}: {:e} against {want:e}",
                    cell[1 + k]
                );
            }
        }
    }
}
