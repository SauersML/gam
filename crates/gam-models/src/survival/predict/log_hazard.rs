//! Transformation (Royston-Parmar) and Weibull survival, with one cause or several.
//!
//! The log cumulative hazard of cause `k` at time `t` for row `x` is linear in the coefficients:
//!
//! ```text
//! w_k(t, x) = log H_k = T(t)·β_time,k + o(t) + x·β_cov,k + offset,
//! w_k'(t)   = d w_k/dt = T'(t)·β_time,k + o'(t),
//! ```
//!
//! where `T` holds the time basis and `o` is the parametric baseline.
//! Every surface follows from `(w, w')`: `H = e^w`, `S = e^{-H}`, `h = H·w'`, and with several
//! causes the cumulative incidence `∫ h_k·exp(−Σ_j H_j) dt`. The time rows are the same for every
//! row of data, so they are built once per grid, and no surface needs a whole prediction to be
//! repeated at another coefficient vector.
//!
//! Under a normal coefficient posterior `(w, w')` is exactly bivariate normal at each cell, and the
//! single-cause surfaces have closed forms ([`IndexLaw`]). Everything else, which is a truncated
//! posterior and every functional of the whole curve, integrates over [`CoefficientLaw`]'s nodes
//! (gam#3575, gam#3560). At each of them a single-cause cell whose survival is in its tail is
//! integrated exactly along its own `w` ([`HazardLine`]).

use std::ops::Range;

use ndarray::{ArrayView1, Axis};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use super::surface::*;
use super::*;
use crate::coefficient_law::{
    CoefficientLaw, FarConstraints, FunctionalScale, Functionals, HazardLine, IntegratedRow,
    NODE_CHUNK_FUNCTIONALS,
};
use gam_solve::pirls::LinearInequalityConstraints;
use gam_solve::quadrature::{
    QuadratureContext, lognormal_laplace_unit_log_term_shared, normal_expectation_nd_adaptive_result,
};

/// Gauss-Legendre points per panel of the cumulative-incidence integral. A panel holds no
/// time-basis knot, so the integrand is analytic on it, and is short enough that the hazards change
/// by a bounded factor across it ([`IncidenceRule::new`]).
const INCIDENCE_POINTS: usize = 5;

/// Octaves below the first requested time that the cumulative-incidence integral resolves. The
/// hazard before them enters by its cumulative total, whose split between the causes is exact to
/// first order in it.
const INCIDENCE_ORIGIN_OCTAVES: i32 = 10;

/// `(w, w')` of a saved transformation or Weibull model on one prediction frame.
pub(super) struct LogHazardModel<'a> {
    fit: &'a UnifiedFitResult,
    likelihood_mode: SurvivalLikelihoodMode,
    /// Each cause's coefficients in the joint vector: its time columns, then its covariates.
    blocks: Vec<Range<usize>>,
    time: TimeDesign,
    covariates: DesignMatrix,
    offset: Array1<f64>,
    exit: Vec<f64>,
    reported: ReportedTimes<TimeRows>,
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
    pub(super) fn new(req: &SurvivalPredictRequest<'a>) -> Result<Self, SurvivalPredictError> {
        let model = req.model;
        let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
        let fit = saved_fit_result(model)?;
        let causes = saved_cause_count(model);
        let blocks = if causes == 1 {
            std::iter::once(0..fit.beta.len()).collect()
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
            if start != fit.beta.len() {
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "saved survival coefficient blocks total {start} entries, but the joint \
                         vector has {}",
                        fit.beta.len()
                    ),
                });
            }
            blocks
        };
        let time = TimeDesign::of_model(model, likelihood_mode, None)?;
        let (covariates, offset) = covariate_block(
            req,
            &model.resolved_termspec,
            "resolved_termspec",
            req.primary_offset,
        )?;
        let width = time.width + covariates.ncols();
        for block in &blocks {
            if block.len() != width {
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "survival coefficient mismatch: a cause has {} coefficients but its \
                         design has {width} columns",
                        block.len()
                    ),
                });
            }
        }
        let exit = window_times(req)?.1;
        let reported = ReportedTimes::new(req.time_grid, &exit, |times| time.rows(times))?;
        Ok(Self {
            fit,
            likelihood_mode,
            blocks,
            time,
            covariates,
            offset,
            exit,
            reported,
        })
    }

    /// The log cumulative hazard block every cause has its own coefficients on.
    pub(super) fn fitted_rows(
        &self,
        entry: &Array1<f64>,
        exit: &Array1<f64>,
    ) -> Result<LogHazardRows, SurvivalPredictError> {
        let mut log_hazard = self.time.window(entry, exit)?;
        let constant = Array2::<f64>::zeros((self.covariates.nrows(), self.covariates.ncols()));
        log_hazard.append(self.covariates.clone(), self.covariates.clone(), constant.into())?;
        log_hazard.entry_offset += &self.offset;
        log_hazard.exit_offset += &self.offset;
        Ok(LogHazardRows {
            causes: self.blocks.clone(),
            log_hazard,
        })
    }

    fn rows(&self) -> usize {
        self.exit.len()
    }

    fn chunk(&self, rows: Range<usize>) -> Result<Chunk, SurvivalPredictError> {
        Ok(Chunk {
            covariates: design_rows(&self.covariates, rows.clone())?,
            offset: self.offset.slice(s![rows.clone()]).to_owned(),
            exit: self.time.rows(&self.exit[rows.clone()])?,
            rows,
        })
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

    /// The posterior moments of [`Self::exit_index`] in every row. It is linear in the coefficients,
    /// so they are exact under every law.
    fn exit_moments(
        &self,
        cause: usize,
        law: &CoefficientLaw,
    ) -> Result<Array1<PosteriorMoment>, SurvivalPredictError> {
        let block = self.blocks[cause].clone();
        let covariance = law.covariance().slice(s![block.clone(), block]);
        let split = self.time.width;
        let chunks = map_row_chunks(self.rows(), ROW_CHUNK, |rows| {
            let chunk = self.chunk(rows)?;
            let mut design = Array2::<f64>::zeros((chunk.rows.len(), covariance.nrows()));
            design.slice_mut(s![.., ..split]).assign(&chunk.exit.level);
            design.slice_mut(s![.., split..]).assign(&chunk.covariates);
            let variance = row_dots(&design.dot(&covariance), &design);
            Ok(self
                .exit_index(cause, law.mean().view(), &chunk)
                .iter()
                .zip(&variance)
                .map(|(&mean, variance)| {
                    PosteriorMoment::from_mean_variance(mean, variance.max(0.0))
                })
                .collect::<Vec<_>>())
        })?;
        Ok(chunks.into_iter().flat_map(|(_, part)| part).collect())
    }

    /// The central interval at `level` of [`Self::exit_index`], whose posterior moments are `moments`,
    /// in every row.
    fn exit_band(
        &self,
        cause: usize,
        law: &CoefficientLaw,
        moments: &Array1<PosteriorMoment>,
        level: f64,
    ) -> Result<(Array1<f64>, Array1<f64>), SurvivalPredictError> {
        let (lower, upper): (Vec<f64>, Vec<f64>) = if law.is_normal() {
            let z = gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level)?;
            let interval = |moment: &PosteriorMoment| {
                let spread = z * moment.variance().sqrt();
                (moment.mean() - spread, moment.mean() + spread)
            };
            moments.iter().map(interval).unzip()
        } else {
            let functionals = Functionals {
                scales: vec![FunctionalScale::Unbounded],
                banded: vec![0],
                level,
                sums: Vec::new(),
            };
            let block = &self.blocks[cause];
            let split = block.start + self.time.width;
            let chunks = map_row_chunks(self.rows(), NODE_CHUNK_FUNCTIONALS, |rows| {
                let chunk = self.chunk(rows)?;
                let offset = (&chunk.exit.level_offset + &chunk.offset).insert_axis(Axis(1));
                let integrated = law.integrate(
                    chunk.rows.len(),
                    &functionals,
                    &|nodes| {
                        let time = nodes.slice(s![.., block.start..split]);
                        let covariates = nodes.slice(s![.., split..block.end]);
                        Ok(chunk.exit.level.dot(&time.t())
                            + chunk.covariates.dot(&covariates.t())
                            + &offset)
                    },
                    &|index: &Array2<f64>, node, row, values| values[0] = index[[row, node]],
                )?;
                Ok(integrated.into_iter().map(|row| row.bands[0]).collect::<Vec<_>>())
            })?;
            chunks.into_iter().flat_map(|(_, band)| band).unzip()
        };
        Ok((lower.into(), upper.into()))
    }

    /// The exact normal law of `(w, w')` in every cell of the chunk under a normal coefficient
    /// posterior, `rows × time rows`, or `rows × 1` where every data row has its own time row.
    fn index_laws(
        &self,
        cause: usize,
        law: &CoefficientLaw,
        chunk: &Chunk,
    ) -> Array2<IndexLaw> {
        let time = self.reported.rows(&chunk.exit);
        let own_row = matches!(self.reported, ReportedTimes::OwnExit(_));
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

    /// Each cause's surfaces at the fit's own coefficients.
    fn cause_surfaces(&self) -> Result<Vec<CauseSurfaces>, SurvivalPredictError> {
        let columns = self.reported.columns();
        let causes = self.blocks.len();
        let chunks = map_row_chunks(self.rows(), ROW_CHUNK, |rows| {
            let chunk = self.chunk(rows)?;
            let time = self.reported.rows(&chunk.exit);
            (0..causes)
                .map(|cause| {
                    let parts = self.index_parts(cause, self.fit.beta.view(), time, &chunk);
                    let mut out = CauseSurfaces::origin(chunk.rows.len(), columns);
                    for row in 0..chunk.rows.len() {
                        let cells = self.reported.cells(chunk.rows.start + row);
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
        let mut surfaces: Vec<CauseSurfaces> =
            (0..causes).map(|_| CauseSurfaces::origin(self.rows(), columns)).collect();
        for (start, parts) in chunks {
            for (whole, part) in surfaces.iter_mut().zip(&parts) {
                whole.assign_rows(start, part);
            }
        }
        Ok(surfaces)
    }

    /// The covariance of each constraint of cause `cause` in `far` with `w`, as a part per time row
    /// and a part per data row.
    fn constraint_covariances(
        &self,
        cause: usize,
        far: &FarConstraints,
        chunk: &Chunk,
    ) -> [Array2<f64>; 2] {
        let block = &self.blocks[cause];
        let split = block.start + self.time.width;
        let time = self.reported.rows(&chunk.exit);
        [
            far.covariances.slice(s![.., block.start..split]).dot(&time.level.t()),
            far.covariances.slice(s![.., split..block.end]).dot(&chunk.covariates.t()),
        ]
    }

    /// The single-cause posterior moments under a normal `law`, every cell in closed form, and the
    /// cells in which that is not the fit's posterior: the event density weights the law with
    /// `e^w·S`, which brings a constraint within its reach there.
    fn closed_form_moments(
        &self,
        law: &CoefficientLaw,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
    ) -> Result<(SurvivalPosteriorMoments, Vec<[usize; 2]>), SurvivalPredictError> {
        let shape = plugin.survival.dim();
        let mut moments = SurvivalPosteriorMoments::zeros(shape.0, shape.1);
        moments.survival.fill(PosteriorMoment::point(1.0));
        let mut band = band_level.map(|_| Array2::from_elem(shape, (1.0, 1.0)));
        let z = band_level
            .map(|level| gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level))
            .transpose()?;
        let far = law.far_constraints();
        let chunks = map_row_chunks(self.rows(), ROW_CHUNK, |rows| {
            let chunk = self.chunk(rows)?;
            let context = QuadratureContext::new();
            let laws = self.index_laws(0, law, &chunk);
            let constraints =
                far.as_ref().map(|far| (far, self.constraint_covariances(0, far, &chunk)));
            let mut out = Vec::with_capacity(laws.len());
            for row in 0..chunk.rows.len() {
                let cells = self.reported.cells(chunk.rows.start + row);
                for (column, cell) in cells.iter().enumerate() {
                    let Some(cell) = cell else { continue };
                    let index = &laws[[row, cell.column()]];
                    let (density, pull) = index.event_density(&context);
                    let reached = constraints.as_ref().is_some_and(|(far, [by_time, by_row])| {
                        !far.stay_out_of_reach(|constraint| {
                            pull * (by_time[[constraint, cell.of(row)]] + by_row[[constraint, row]])
                        })
                    });
                    out.push((
                        [row, column],
                        index.survival(&context)?,
                        (density, reached),
                        z.map(|z| index.survival_interval(z)),
                    ));
                }
            }
            Ok(out)
        })?;
        let mut reaching = Vec::new();
        for (start, cells) in chunks {
            for ([row, column], survival, (density, reached), interval) in cells {
                let cell = [start + row, column];
                if reached {
                    reaching.push(cell);
                }
                moments.survival[cell] = survival;
                moments.density_mean[cell] = density;
                if let (Some(band), Some(interval)) = (band.as_mut(), interval) {
                    band[cell] = interval;
                }
            }
        }
        moments.survival_band = band;
        Ok((moments, reaching))
    }

    /// The single-cause posterior moments over the nodes of `law`, all of which the fit admits: of
    /// every cell, or of those in `reached` alone. The cells of `reached`, and of every cell those
    /// whose survival is in its tail, take their exact moments along their own `w` at each node.
    fn node_moments(
        &self,
        law: &CoefficientLaw,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
        reached: Option<&Array2<bool>>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
        integrate_family_along(
            law,
            plugin,
            band_level,
            false,
            |rows| {
                let chunk = self.chunk(rows)?;
                let lines = self.cell_lines(law, &chunk, reached);
                Ok((chunk, lines))
            },
            |(chunk, lines), nodes| {
                let time = self.reported.rows(&chunk.exit);
                Ok((self.node_tables(0, nodes, time, chunk), lines.at(nodes)))
            },
            |(chunk, lines), (tables, at): &(NodeTables, LineTables), node, row, values, laws| {
                let first = chunk.rows.start;
                for (column, cell) in self.reported.cells(first + row).iter().enumerate() {
                    let wanted = reached.is_none_or(|reached| reached[[first + row, column]]);
                    let time_row = cell.filter(|_| wanted).map(|cell| cell.of(row));
                    let (cumulative, hazard) = match time_row {
                        None => (0.0, 0.0),
                        Some(t) => tables.hazards(node, t, row),
                    };
                    let survival = (-cumulative).exp();
                    let places = [2 * column, 2 * column + 1];
                    values[places[0]] = survival;
                    values[places[1]] = if survival == 0.0 { 0.0 } else { survival * hazard };
                    if let Some(line) = lines.of_cell[[row, column]]
                        && places.iter().any(|&place| laws.wants(place))
                        && let Some(moments) = lines.moments(line, at, node)
                    {
                        for (place, moment) in places.into_iter().zip(moments) {
                            laws.give(place, moment);
                        }
                    }
                }
            },
        )
    }

    /// The lines of the cells of `chunk` that [`Self::node_moments`] integrates along their own `w`.
    fn cell_lines(
        &self,
        law: &CoefficientLaw,
        chunk: &Chunk,
        reached: Option<&Array2<bool>>,
    ) -> CellLines {
        let mut out = CellLines {
            of_cell: Array2::from_elem((chunk.rows.len(), self.reported.columns()), None),
            lines: Vec::new(),
            constraints: None,
        };
        let Some(gaussian) = law.cut_gaussian() else {
            return out;
        };
        let laws = self.index_laws(0, law, chunk);
        let time = self.reported.rows(&chunk.exit);
        let block = &self.blocks[0];
        let split = block.start + self.time.width;
        for row in 0..chunk.rows.len() {
            let cells = self.reported.cells(chunk.rows.start + row);
            for (column, cell) in cells.iter().enumerate() {
                let Some(cell) = cell else { continue };
                let index_law = &laws[[row, cell.column()]];
                let wanted = reached.map_or_else(
                    || index_law.survival_in_tail(),
                    |reached| reached[[chunk.rows.start + row, column]],
                );
                if !wanted {
                    continue;
                }
                let t = cell.of(row);
                let mut index = Array1::zeros(law.mean().len());
                let mut rate = index.clone();
                index.slice_mut(s![block.start..split]).assign(&time.level.row(t));
                index.slice_mut(s![split..block.end]).assign(&chunk.covariates.row(row));
                rate.slice_mut(s![block.start..split]).assign(&time.rate.row(t));
                let offset = time.level_offset[t] + chunk.offset[row];
                let early = index_law.survival_is_early();
                let line = HazardLine::new(gaussian, index.view(), offset, rate.view(), early);
                if let Some(line) = line {
                    out.of_cell[[row, column]] = Some(out.lines.len());
                    out.lines.push(CellLine {
                        line,
                        index,
                        offset,
                        rate,
                        rate_offset: time.rate_offset[t],
                    });
                }
            }
        }
        if !out.lines.is_empty() {
            out.constraints = Some(gaussian.constraints.clone());
        }
        out
    }

    /// `f` over groups of rows that share one incidence rule: `size` rows of a time grid at a
    /// time, or each row by itself, in parallel, at the rows' own exits. `centre` is the coefficient
    /// vector the rules are laid out for.
    fn for_incidence_groups<T: Send>(
        &self,
        size: usize,
        centre: &Array1<f64>,
        f: impl Fn(&IncidenceRule, &Chunk) -> Result<T, SurvivalPredictError> + Sync,
    ) -> Result<Vec<(usize, T)>, SurvivalPredictError> {
        let centre = centre.view();
        let causes: Vec<ArrayView1<'_, f64>> =
            (0..self.blocks.len()).map(|cause| self.split(cause, &centre).0).collect();
        match &self.reported {
            ReportedTimes::Grid { times, .. } => {
                let rule = IncidenceRule::new(&self.time, times, &causes)?;
                (0..self.rows())
                    .step_by(size)
                    .map(|start| {
                        let chunk = self.chunk(start..(start + size).min(self.rows()))?;
                        Ok((start, f(&rule, &chunk)?))
                    })
                    .collect()
            }
            ReportedTimes::OwnExit(cells) => (0..self.rows())
                .into_par_iter()
                .map(|row| {
                    let time = cells[row].map_or(0.0, |_| self.exit[row]);
                    let rule = IncidenceRule::new(&self.time, &[time], &causes)?;
                    Ok((row, f(&rule, &self.chunk(row..row + 1)?)?))
                })
                .collect(),
        }
    }

    /// The cumulative incidence of every cause and the overall survival at the fit's own
    /// coefficients.
    fn plugin_incidence(
        &self,
    ) -> Result<(Vec<Array2<f64>>, Array2<f64>), SurvivalPredictError> {
        let causes = self.blocks.len();
        let columns = self.reported.columns();
        let nodes = self.fit.beta.view().insert_axis(Axis(0));
        let groups = self.for_incidence_groups(ROW_CHUNK, &self.fit.beta, |rule, chunk| {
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
        let causes = self.blocks.len();
        let columns = self.reported.columns();
        let mut out = CompetingRisksMoments::origin(causes, self.rows(), columns, band_level);
        for (cause, moments) in out.linear_predictor.iter_mut().enumerate() {
            *moments = self.exit_moments(cause, law)?;
            if let (Some(bands), Some(level)) = (out.bands.as_mut(), band_level) {
                let (lower, upper) = self.exit_band(cause, law, moments, level)?;
                bands.eta_lower.push(lower);
                bands.eta_upper.push(upper);
            }
        }

        // The surfaces of one cause at one time. Under a normal law they are closed forms; the
        // hazard's band is the one that is not.
        if law.is_normal() {
            let z = band_level
                .map(|level| gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level))
                .transpose()?;
            for cause in 0..causes {
                let chunks = map_row_chunks(self.rows(), ROW_CHUNK, |rows| {
                    let chunk = self.chunk(rows)?;
                    let context = QuadratureContext::new();
                    let laws = self.index_laws(cause, law, &chunk);
                    let mut cells_out = Vec::with_capacity(laws.len());
                    for row in 0..chunk.rows.len() {
                        let cells = self.reported.cells(chunk.rows.start + row);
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
            sums: (0..columns)
                .map(|column| (column * stride..=column * stride + causes).collect())
                .collect(),
        };
        let size = NODE_CHUNK_FUNCTIONALS.div_ceil(stride * columns);
        let groups = self.for_incidence_groups(size, law.mean(), |rule, chunk| {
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

impl SurvivalFamily for LogHazardModel<'_> {
    fn plugin(&self) -> Result<SurvivalPredictResult, SurvivalPredictError> {
        let mut surfaces = self.cause_surfaces()?;
        match (surfaces.pop(), surfaces.is_empty()) {
            (Some(only), true) => {
                Ok(only.into_result(self.reported.times(&self.exit), self.likelihood_mode))
            }
            _ => Err(SurvivalPredictError::UnsupportedConfiguration {
                reason: format!(
                    "a single-event survival prediction needs a model with one cause; this one has \
                     {}. Predict its competing risks instead",
                    self.blocks.len()
                ),
            }),
        }
    }

    fn moments(
        &self,
        mode: InferenceCovarianceMode,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
        let law = &coefficient_law(self.fit, mode)?;
        let mut moments = if law.is_normal() {
            let (mut moments, reaching) = self.closed_form_moments(law, plugin, band_level)?;
            if !reaching.is_empty() {
                let mut reached = Array2::from_elem(plugin.survival.dim(), false);
                for &cell in &reaching {
                    reached[cell] = true;
                }
                let inside = self.node_moments(law, plugin, band_level, Some(&reached))?;
                for cell in reaching {
                    moments.survival[cell] = inside.survival[cell];
                    moments.density_mean[cell] = inside.density_mean[cell];
                    if let (Some(band), Some(kept)) =
                        (moments.survival_band.as_mut(), inside.survival_band.as_ref())
                    {
                        band[cell] = kept[cell];
                    }
                }
            }
            moments
        } else {
            self.node_moments(law, plugin, band_level, None)?
        };
        moments.eta = self.exit_moments(0, law)?;
        Ok(moments)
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

/// One cell that is integrated along its own `w = index·β + offset`, with `w' = rate·β + rate_offset`.
struct CellLine {
    line: HazardLine,
    index: Array1<f64>,
    offset: f64,
    rate: Array1<f64>,
    rate_offset: f64,
}

/// The cells of a chunk that are integrated along their own `w`.
struct CellLines {
    /// Each cell's place in `lines`, data row × reported time.
    of_cell: Array2<Option<usize>>,
    lines: Vec<CellLine>,
    /// The fit's constraints, where there is a line for them to end.
    constraints: Option<LinearInequalityConstraints>,
}

/// [`CellLines`] at a block of coefficient nodes.
struct LineTables {
    /// `(w, w')` of each line at every node.
    index: Vec<[Array1<f64>; 2]>,
    /// Each constraint's slack, node × constraint.
    slack: Array2<f64>,
}

impl CellLines {
    fn at(&self, nodes: ArrayView2<'_, f64>) -> LineTables {
        let at_nodes = |contrast: &Array1<f64>, offset: f64| nodes.dot(contrast) + offset;
        LineTables {
            index: self
                .lines
                .iter()
                .map(|cell| {
                    [at_nodes(&cell.index, cell.offset), at_nodes(&cell.rate, cell.rate_offset)]
                })
                .collect(),
            slack: match &self.constraints {
                Some(constraints) => nodes.dot(&constraints.a.t()) - &constraints.b,
                None => Array2::zeros((nodes.nrows(), 0)),
            },
        }
    }

    /// The moments of the survival and the event density along line `line` through node `node`.
    fn moments(&self, line: usize, at: &LineTables, node: usize) -> Option<[PosteriorMoment; 2]> {
        let [index, rate] = &at.index[line];
        self.lines[line].line.moments(index[node], rate[node], at.slack.row(node))
    }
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
    ///
    /// Beside it, `E[g'(w)]/E[g(w)]`: how far the weight `g` moves the mean of any coefficient, in
    /// units of its covariance with `w`.
    fn event_density(&self, context: &QuadratureContext) -> (f64, f64) {
        let sd = self.variance.sqrt();
        let log_tilted = |power: f64| {
            let log_survival = lognormal_laplace_unit_log_term_shared(
                context,
                self.mean + power * self.variance,
                sd,
            )
            .0;
            power * self.mean + 0.5 * power * power * self.variance + log_survival
        };
        let [first, second] = [1.0, 2.0].map(log_tilted);
        let density = self.rate * first.exp()
            + if self.covariance == 0.0 {
                0.0
            } else {
                self.covariance * (first.exp() - second.exp())
            };
        (density, 1.0 - (second - first).exp())
    }

    /// Whether the survival at the mean of `w` is nearer to one than to zero.
    fn survival_is_early(&self) -> bool {
        self.mean.exp() < std::f64::consts::LN_2
    }

    /// Whether the survival is in its tail: between one deviation of `w` below its mean and one above
    /// it changes by more than twice its distance from zero or one. Rare coefficients can then carry
    /// most of its spread.
    fn survival_in_tail(&self) -> bool {
        let early = self.survival_is_early();
        let distance = |w: f64| {
            let hazard = w.exp();
            if early { -(-hazard).exp_m1() } else { (-hazard).exp() }
        };
        let sd = self.variance.sqrt();
        let change = distance(self.mean + sd) - distance(self.mean - sd);
        change.abs() > 2.0 * distance(self.mean)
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

/// `ends` with each panel cut into at least `pieces(panel, ln(high/low))` equal parts of `log t`.
fn subdivided(ends: &[f64], pieces: impl Fn(usize, f64) -> f64) -> Vec<f64> {
    let mut out = vec![ends[0]];
    for (panel, pair) in ends.windows(2).enumerate() {
        let log_ratio = (pair[1] / pair[0]).ln();
        let pieces = pieces(panel, log_ratio).ceil().max(1.0) as usize;
        out.extend(
            (1..pieces).map(|piece| pair[0] * (log_ratio * piece as f64 / pieces as f64).exp()),
        );
        out.push(pair[1]);
    }
    out.dedup();
    out
}

impl IncidenceRule {
    /// The rule for curves near those of `centre`, each cause's time coefficients.
    ///
    /// A panel is at most one octave, and no cause's `log H` moves by more than about one across
    /// it at `centre`, so a steep cause is resolved as well as a flat one.
    fn new(
        design: &TimeDesign,
        times: &[f64],
        centre: &[ArrayView1<'_, f64>],
    ) -> Result<Self, SurvivalPredictError> {
        let mut ends: Vec<f64> = times.iter().copied().filter(|t| *t > 0.0).collect();
        ends.sort_by(f64::total_cmp);
        ends.dedup();
        if let (Some(&first), Some(&last)) = (ends.first(), ends.last()) {
            let start = first * 0.5_f64.powi(INCIDENCE_ORIGIN_OCTAVES);
            ends.push(start);
            ends.extend(design.breaks().filter(|t| *t > start && *t < last));
            ends.sort_by(f64::total_cmp);
            ends.dedup();
            ends = subdivided(&ends, |_, log_ratio| log_ratio / std::f64::consts::LN_2);
            let middles = ends.windows(2).map(|pair| (pair[0] * pair[1]).sqrt());
            let probes: Vec<f64> = ends.iter().copied().chain(middles).collect();
            let rows = design.rows(&probes)?;
            // The largest `|d log H/d log t|` of any cause at each probe.
            let mut slope = vec![0.0_f64; probes.len()];
            for coefficients in centre {
                let rate = rows.rate.dot(coefficients) + &rows.rate_offset;
                for ((slope, t), rate) in slope.iter_mut().zip(&probes).zip(&rate) {
                    *slope = slope.max((t * rate).abs());
                }
            }
            let middle = ends.len();
            ends = subdivided(&ends, |panel, log_ratio| {
                log_ratio * slope[panel].max(slope[panel + 1]).max(slope[middle + panel])
            });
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

/// The competing-risks prediction: the surfaces `req.estimand` names, with the posterior standard
/// deviations when `req` asks for them and the central bands at `band_level`.
pub(super) fn log_hazard_competing_risks(
    req: &SurvivalPredictRequest<'_>,
    covariance_mode: InferenceCovarianceMode,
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
    let conditional = covariance_mode == InferenceCovarianceMode::Conditional;
    // One pass serves the point and its spread when both describe the conditional law.
    let point = if posterior_mean || (req.with_uncertainty && conditional) {
        Some(model.competing_risks_moments(
            &coefficient_law(model.fit, InferenceCovarianceMode::Conditional)?,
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
        times: model.reported.times(&model.exit),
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
            for surfaces in model.cause_surfaces()? {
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
    use crate::survival::construction::SurvivalTimeBasisConfig;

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
            let (density, pull) = law.event_density(&context);
            let weight = |w: f64| w.exp() * survival(w);
            close("E[f]", density, expect(&|w| slope(w) * weight(w)), 1e-9);
            close(
                "E[w·g]/E[g]",
                mean + variance * pull,
                expect(&|w| w * weight(w)) / expect(&weight),
                1e-8,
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

    /// Weibull causes of very different shape, whose hazard ratio changes by orders of magnitude
    /// over the grid; in the second pair one hazard rises as `t^39` across the time where the other
    /// is flat. The incidence is compared with a fine midpoint sum of `h_k·S`, and with the overall
    /// survival it must complete to one.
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
            inverse_link: None,
            width: 1,
        };
        for (shapes, factors, times) in [
            ([0.5, 4.0], [0.6, 0.05], [0.0, 0.01, 0.7, 3.0, 8.0]),
            ([1.0, 40.0], [0.5, 1.0], [0.0, 0.2, 0.9, 1.05, 1.5]),
        ] {
            let coefficients = shapes.map(|shape| Array1::from_elem(1, shape));
            let rule = IncidenceRule::new(
                &design,
                &times,
                &[coefficients[0].view(), coefficients[1].view()],
            )
            .expect("incidence rule");
            let tables: Vec<NodeTables> = coefficients
                .iter()
                .zip(factors)
                .map(|(beta, factor)| NodeTables {
                    level: (rule.time.level.dot(beta) + &rule.time.level_offset)
                        .mapv(f64::exp)
                        .insert_axis(Axis(0)),
                    rate: (rule.time.rate.dot(beta) + &rule.time.rate_offset).insert_axis(Axis(0)),
                    row: Array2::from_elem((1, 1), factor),
                })
                .collect();
            let mut values = vec![0.0; times.len() * 3];
            rule.evaluate(&tables, 0, 0, &mut values);
            assert_eq!(&values[..3], &[1.0, 0.0, 0.0]);
            let cumulative = |k: usize, t: f64| factors[k] * t.powf(shapes[k]);
            for (cell, &t) in values.chunks_exact(3).zip(&times).skip(1) {
                let overall = (-cumulative(0, t) - cumulative(1, t)).exp();
                assert!((cell[0] - overall).abs() <= 1e-14);
                assert!((cell.iter().sum::<f64>() - 1.0).abs() <= 1e-13);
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
                        "cause {k} of shapes {shapes:?} at {t}: {:e} against {want:e}",
                        cell[1 + k]
                    );
                }
            }
        }
    }
}
