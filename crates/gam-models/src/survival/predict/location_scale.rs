//! Location-scale survival.
//!
//! With location `m(x, t)`, log scale `s(x, t)`, monotone time transform `h(t)` and link wiggle `w`,
//! a row's residual index and its rate are
//!
//! ```text
//! q  = −e^{−s}·m,            q' = e^{−s}·(m·s' − m'),
//! η  = e^{−s}·h + q + w(q),  η' = e^{−s}·(h' − h·s') + (1 + w'(q))·q',
//! ```
//!
//! and `S = 1 − F(η)`, `f = F'(η)·η'` for the residual distribution `F`. Without a wiggle a cell reads
//! `(h − m, s)` and their rates alone, and under a normal posterior its surfaces integrate the law of
//! those ([`ScaledIndexCell`]). Every other posterior surface integrates over the nodes of the fit's
//! [`CoefficientLaw`], each a coefficient vector the fit admits (gam#3038, gam#3560).

use std::ops::Range;

use ndarray::{ArrayView1, Axis};

use super::scaled_index::ScaledIndexCell;
use super::surface::*;
use super::*;
use crate::coefficient_law::CoefficientLaw;
use crate::sigma_link::exp_sigma_inverse_from_eta_scalar;
use crate::survival::construction::{
    SURVIVAL_TIME_FLOOR, SlopeTimeMarginRows, TimeMarginAbscissa, slope_time_margin_rows,
};
use crate::survival::location_scale::{
    SurvivalLocationScaleTimeParameterization, inverse_link_log_survival_checked,
    inverse_link_survival_prob_checked, replay_survival_covariate_channels, survival_q0_from_eta,
    validate_predict_inverse_link,
};
use gam_solve::mixture_link::inverse_link_mu_d1_for_inverse_link;

/// A monotone wiggle and its place in the joint coefficient vector.
struct Wiggle {
    knots: Array1<f64>,
    degree: usize,
    block: Range<usize>,
}

impl Wiggle {
    /// `(w, w')` at every entry of `at` under the joint coefficients `node`.
    fn value_and_slope(
        &self,
        at: ArrayView1<'_, f64>,
        node: ArrayView1<'_, f64>,
    ) -> Result<(Array1<f64>, Array1<f64>), String> {
        let coefficients = node.slice(s![self.block.clone()]);
        let derivative = |order| -> Result<Array1<f64>, String> {
            let rows = monotone_wiggle_basis_with_derivative_order(
                at,
                &self.knots,
                self.degree,
                order,
            )?;
            if rows.ncols() != coefficients.len() {
                return Err(format!(
                    "saved wiggle has {} coefficients but its basis has {} columns",
                    coefficients.len(),
                    rows.ncols()
                ));
            }
            Ok(rows.dot(&coefficients))
        };
        Ok((derivative(0)?, derivative(1)?))
    }
}

/// The location or the log scale: a covariate block, tensored with a margin in time when it varies
/// along follow-up.
struct Channel {
    design: DesignMatrix,
    offset: Array1<f64>,
    margin: Option<SurvivalCovariateTimeBasis>,
    block: Range<usize>,
}

/// A channel's covariate rows of one chunk.
struct ChannelRows {
    design: Array2<f64>,
    offset: Array1<f64>,
}

/// A channel at a block of coefficient nodes.
enum ChannelTable {
    /// Node × data row.
    Static(Array2<f64>),
    /// The value and its time derivative, node × cell.
    Varying(Array2<f64>, Array2<f64>),
}

impl ChannelTable {
    #[inline]
    fn at(&self, node: usize, row: usize, cell: usize) -> (f64, f64) {
        match self {
            Self::Static(value) => (value[[node, row]], 0.0),
            Self::Varying(value, rate) => (value[[node, cell]], rate[[node, cell]]),
        }
    }
}

impl Channel {
    fn new(
        req: &SurvivalPredictRequest<'_>,
        saved: &Option<TermCollectionSpec>,
        name: &str,
        offset: &Array1<f64>,
        margin: Option<SurvivalCovariateTimeBasis>,
        block: Range<usize>,
    ) -> Result<Self, SurvivalPredictError> {
        let (design, composed) = covariate_block(req, saved, name, offset)?;
        if margin.is_some() && composed != *offset {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "saved time-varying location-scale {name} cannot carry a non-zero smooth anchor"
                ),
            });
        }
        let margin_width = margin
            .as_ref()
            .map_or(1, |margin| margin.knots.len().saturating_sub(margin.degree + 1));
        if design.ncols() * margin_width != block.len() {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "saved location-scale {name} has {} coefficients but its design has {} columns",
                    block.len(),
                    design.ncols() * margin_width
                ),
            });
        }
        Ok(Self {
            design,
            offset: composed,
            margin,
            block,
        })
    }

    fn rows(&self, rows: Range<usize>) -> Result<ChannelRows, SurvivalPredictError> {
        Ok(ChannelRows {
            design: design_rows(&self.design, rows.clone())?,
            offset: self.offset.slice(s![rows]).to_owned(),
        })
    }

    /// The channel over one window per row.
    fn window(&self, entry: &Array1<f64>, exit: &Array1<f64>) -> Result<EntryExitBlock, String> {
        let replay = replay_survival_covariate_channels(
            &self.design,
            &self.offset,
            entry,
            exit,
            self.margin.as_ref(),
            "saved location-scale survival",
        )?;
        let rows = exit.len();
        Ok(EntryExitBlock {
            entry: replay.design_entry.unwrap_or_else(|| replay.design_exit.clone()),
            exit_rate: replay
                .design_derivative_exit
                .unwrap_or_else(|| Array2::<f64>::zeros((rows, replay.design_exit.ncols())).into()),
            exit: replay.design_exit,
            entry_offset: replay.offset.clone(),
            exit_offset: replay.offset,
            exit_rate_offset: Array1::zeros(rows),
        })
    }

    fn margin_rows(&self, times: &[f64]) -> Result<Option<SlopeTimeMarginRows>, String> {
        self.margin
            .as_ref()
            .map(|margin| {
                slope_time_margin_rows(margin, ArrayView1::from(times), TimeMarginAbscissa::Exit)
            })
            .transpose()
    }

    /// The gradients of the channel and of its time derivative in its coefficients.
    fn gradients(
        &self,
        rows: &ChannelRows,
        row: usize,
        margin: Option<&SlopeTimeMarginRows>,
        time: usize,
    ) -> [Array1<f64>; 2] {
        let covariates = rows.design.row(row);
        match margin {
            None => [covariates.to_owned(), Array1::zeros(covariates.len())],
            Some(margin) => [&margin.value, &margin.derivative].map(|margin| {
                let margin = margin.row(time);
                covariates.iter().flat_map(|x| margin.iter().map(move |t| x * t)).collect()
            }),
        }
    }

    fn table(
        &self,
        nodes: ArrayView2<'_, f64>,
        rows: &ChannelRows,
        margin: Option<&SlopeTimeMarginRows>,
        layout: CellLayout,
    ) -> Result<ChannelTable, String> {
        let block = nodes.slice(s![.., self.block.clone()]);
        let Some(margin) = margin else {
            return Ok(ChannelTable::Static(block.dot(&rows.design.t()) + &rows.offset));
        };
        let mut value = Array2::zeros((nodes.nrows(), layout.cells()));
        let mut rate = value.clone();
        for (node, coefficients) in block.outer_iter().enumerate() {
            // The tensor product's column `i·width + j` is covariate column `i` times margin
            // column `j`.
            let coefficients = coefficients
                .to_shape((rows.design.ncols(), margin.value.ncols()))
                .map_err(|error| format!("time-varying coefficient layout: {error}"))?;
            let by_margin = rows.design.dot(&coefficients);
            for (cell, row, time) in layout.iter() {
                let by_margin = by_margin.row(row);
                value[[node, cell]] = by_margin.dot(&margin.value.row(time)) + rows.offset[row];
                rate[[node, cell]] = by_margin.dot(&margin.derivative.row(time));
            }
        }
        Ok(ChannelTable::Varying(value, rate))
    }
}

/// Which `(data row, time row)` each cell of a chunk is.
#[derive(Clone, Copy)]
enum CellLayout {
    /// Every data row at each of `times` shared times.
    Grid { rows: usize, times: usize },
    /// Every data row at its own time.
    OwnRow { rows: usize },
}

impl CellLayout {
    fn cells(self) -> usize {
        match self {
            Self::Grid { rows, times } => rows * times,
            Self::OwnRow { rows } => rows,
        }
    }

    fn cell(self, row: usize, column: usize) -> usize {
        match self {
            Self::Grid { times, .. } => row * times + column,
            Self::OwnRow { .. } => row,
        }
    }

    /// `(cell, data row, time row)` in cell order.
    fn iter(self) -> impl Iterator<Item = (usize, usize, usize)> {
        (0..self.cells()).map(move |cell| match self {
            Self::Grid { times, .. } => (cell, cell / times, cell % times),
            Self::OwnRow { .. } => (cell, cell, cell),
        })
    }
}

/// Everything that depends only on time, at a set of times.
struct Times {
    /// `h` and `h'`.
    transform: TimeRows,
    /// What time itself adds to `m` and `m'`.
    location: (Array1<f64>, Array1<f64>),
    location_margin: Option<SlopeTimeMarginRows>,
    log_scale_margin: Option<SlopeTimeMarginRows>,
}

/// `(η, η')` at a block of coefficient nodes, node × cell.
struct IndexTable {
    layout: CellLayout,
    index: Array2<f64>,
    rate: Array2<f64>,
}

struct Chunk {
    rows: Range<usize>,
    location: ChannelRows,
    log_scale: ChannelRows,
    exit: Times,
}

/// A saved location-scale survival model on one prediction frame.
pub(super) struct LocationScaleModel {
    fit: UnifiedFitResult,
    link: InverseLink,
    /// The time transform, or `None` where the fit removed it and carries `−log t` in the location
    /// instead (gam#892).
    transform: Option<(TimeDesign, Range<usize>)>,
    time_wiggle: Option<Wiggle>,
    location: Channel,
    log_scale: Channel,
    link_wiggle: Option<Wiggle>,
    exit: Vec<f64>,
    reported: ReportedTimes<Times>,
}

impl LocationScaleModel {
    pub(super) fn new(req: &SurvivalPredictRequest<'_>) -> Result<Self, SurvivalPredictError> {
        let model = req.model;
        let fit = saved_survival_location_scale_fit_result(model)?;
        let link = resolve_survival_inverse_link_from_saved(model)?;
        validate_predict_inverse_link(&link).map_err(String::from)?;
        // The time axis the fit used is saved as such; coefficient values never tell it.
        let structure = model
            .survival_location_scale_structure
            .as_ref()
            .ok_or_else(|| {
                "saved location-scale survival model is missing exact replay structure".to_string()
            })?;
        let block = |role: BlockRole| {
            let mut start = 0usize;
            for block in &fit.blocks {
                let end = start + block.beta.len();
                if block.role == role {
                    return start..end;
                }
                start = end;
            }
            start..start
        };

        let time_block = block(BlockRole::Time);
        let time_wiggle = model.saved_baseline_time_wiggle()?.map(|wiggle| Wiggle {
            block: time_block.end.saturating_sub(wiggle.beta.len())..time_block.end,
            knots: Array1::from(wiggle.knots),
            degree: wiggle.degree,
        });
        let transform = match structure.time_parameterization {
            SurvivalLocationScaleTimeParameterization::ReducedParametricAft => {
                if time_wiggle.is_some() {
                    return Err(SurvivalPredictError::IncompatibleSchema {
                        reason: "saved reduced parametric-AFT location-scale model cannot carry a \
                                 time wiggle"
                            .to_string(),
                    });
                }
                None
            }
            SurvivalLocationScaleTimeParameterization::MonotoneWarp => {
                let design = TimeDesign::of_model(
                    model,
                    SurvivalLikelihoodMode::LocationScale,
                    Some(link.clone()),
                )?;
                let end = time_wiggle.as_ref().map_or(time_block.end, |wiggle| wiggle.block.start);
                let base = time_block.start..end;
                if base.len() != design.width {
                    return Err(SurvivalPredictError::IncompatibleSchema {
                        reason: format!(
                            "saved location-scale time transform has {} coefficients but its \
                             design has {} columns",
                            base.len(),
                            design.width
                        ),
                    });
                }
                Some((design, base))
            }
        };
        let link_wiggle_block = block(BlockRole::LinkWiggle);
        let link_wiggle = if link_wiggle_block.is_empty() {
            None
        } else {
            match (&model.linkwiggle_knots, model.linkwiggle_degree) {
                (Some(knots), Some(degree)) => Some(Wiggle {
                    knots: Array1::from(knots.clone()),
                    degree,
                    block: link_wiggle_block,
                }),
                _ => {
                    return Err(SurvivalPredictError::MissingFitMetadata {
                        reason: "saved location-scale link wiggle has no knots or degree; refit"
                            .to_string(),
                    });
                }
            }
        };
        let location = Channel::new(
            req,
            &model.resolved_termspec,
            "location",
            req.primary_offset,
            structure.threshold_time_basis.clone(),
            block(BlockRole::Threshold),
        )?;
        let log_scale = Channel::new(
            req,
            &model.resolved_termspec_noise,
            "log-scale",
            req.noise_offset,
            structure.log_sigma_time_basis.clone(),
            block(BlockRole::Scale),
        )?;
        let mut model = Self {
            fit,
            link,
            transform,
            time_wiggle,
            location,
            log_scale,
            link_wiggle,
            exit: window_times(req)?.1,
            reported: ReportedTimes::OwnExit,
        };
        model.reported = ReportedTimes::new(req.time_grid, |times| model.times(times))?;
        Ok(model)
    }

    /// The time transform before its wiggle, the location and the log scale.
    pub(super) fn fitted_rows(
        &self,
        entry: &Array1<f64>,
        exit: &Array1<f64>,
    ) -> Result<LocationScaleRows, SurvivalPredictError> {
        let mut location = self.location.window(entry, exit)?;
        let time = match &self.transform {
            Some((design, _)) => design.window(entry, exit)?,
            None => {
                let floored = |time: &f64| time.max(SURVIVAL_TIME_FLOOR);
                location.entry_offset.zip_mut_with(entry, |m, time| *m -= floored(time).ln());
                location.exit_offset.zip_mut_with(exit, |m, time| *m -= floored(time).ln());
                location.exit_rate_offset = exit.map(|time| -1.0 / floored(time));
                let time = self.fit.block_by_role(BlockRole::Time);
                let still = DesignMatrix::from(Array2::<f64>::zeros((
                    exit.len(),
                    time.map_or(0, |block| block.beta.len()),
                )));
                EntryExitBlock {
                    entry: still.clone(),
                    exit: still.clone(),
                    exit_rate: still,
                    entry_offset: Array1::zeros(exit.len()),
                    exit_offset: Array1::zeros(exit.len()),
                    exit_rate_offset: Array1::zeros(exit.len()),
                }
            }
        };
        Ok(LocationScaleRows {
            time,
            location,
            log_scale: self.log_scale.window(entry, exit)?,
        })
    }

    fn times(&self, times: &[f64]) -> Result<Times, SurvivalPredictError> {
        let (transform, location) = match &self.transform {
            Some((design, _)) => (
                design.rows(times)?,
                (Array1::zeros(times.len()), Array1::zeros(times.len())),
            ),
            None => {
                let floored: Array1<f64> =
                    times.iter().map(|t| t.max(SURVIVAL_TIME_FLOOR)).collect();
                (
                    TimeRows::zeros(times.len(), 0),
                    (floored.mapv(|t| -t.ln()), floored.mapv(|t| -1.0 / t)),
                )
            }
        };
        Ok(Times {
            transform,
            location,
            location_margin: self.location.margin_rows(times)?,
            log_scale_margin: self.log_scale.margin_rows(times)?,
        })
    }

    fn chunk(&self, rows: Range<usize>) -> Result<Chunk, SurvivalPredictError> {
        Ok(Chunk {
            location: self.location.rows(rows.clone())?,
            log_scale: self.log_scale.rows(rows.clone())?,
            exit: self.times(&self.exit[rows.clone()])?,
            rows,
        })
    }

    /// `(η, η')` of every cell of `chunk` at `times`, at each of `nodes`.
    fn index(
        &self,
        nodes: ArrayView2<'_, f64>,
        chunk: &Chunk,
        times: &Times,
        layout: CellLayout,
    ) -> Result<IndexTable, String> {
        let base = self.transform.as_ref().map_or(0..0, |(_, block)| block.clone());
        let base = nodes.slice(s![.., base]);
        let mut transform = base.dot(&times.transform.level.t()) + &times.transform.level_offset;
        let mut transform_rate = base.dot(&times.transform.rate.t()) + &times.transform.rate_offset;
        if let Some(wiggle) = &self.time_wiggle {
            for (node, coefficients) in nodes.outer_iter().enumerate() {
                let (value, slope) =
                    wiggle.value_and_slope(transform.row(node), coefficients)?;
                transform.row_mut(node).zip_mut_with(&value, |h, w| *h += w);
                transform_rate.row_mut(node).zip_mut_with(&slope, |rate, w| *rate *= 1.0 + w);
            }
        }
        let location =
            self.location
                .table(nodes, &chunk.location, times.location_margin.as_ref(), layout)?;
        let log_scale =
            self.log_scale
                .table(nodes, &chunk.log_scale, times.log_scale_margin.as_ref(), layout)?;

        let mut index = Array2::<f64>::zeros((nodes.nrows(), layout.cells()));
        let mut rate = index.clone();
        let mut ratio = Array1::<f64>::zeros(layout.cells());
        let mut ratio_rate = ratio.clone();
        for (node, coefficients) in nodes.outer_iter().enumerate() {
            for (cell, row, time) in layout.iter() {
                let (h, h_rate) = (transform[[node, time]], transform_rate[[node, time]]);
                let (mut m, mut m_rate) = location.at(node, row, cell);
                m += times.location.0[time];
                m_rate += times.location.1[time];
                let (s, s_rate) = log_scale.at(node, row, cell);
                let inverse_scale = exp_sigma_inverse_from_eta_scalar(s);
                ratio[cell] = survival_q0_from_eta(m, s);
                ratio_rate[cell] = inverse_scale * (m * s_rate - m_rate);
                index[[node, cell]] = inverse_scale * h + ratio[cell];
                rate[[node, cell]] = inverse_scale * (h_rate - h * s_rate) + ratio_rate[cell];
            }
            if let Some(wiggle) = &self.link_wiggle {
                let (value, slope) = wiggle.value_and_slope(ratio.view(), coefficients)?;
                index.row_mut(node).zip_mut_with(&value, |index, w| *index += w);
                rate.row_mut(node)
                    .zip_mut_with(&(slope * &ratio_rate), |rate, w| *rate += w);
            }
        }
        Ok(IndexTable {
            layout,
            index,
            rate,
        })
    }

    /// The index at the reported times, unless they are the rows' own exits, and at those exits.
    fn tables(
        &self,
        chunk: &Chunk,
        nodes: ArrayView2<'_, f64>,
    ) -> Result<(Option<IndexTable>, IndexTable), String> {
        let rows = chunk.rows.len();
        let grid = match &self.reported {
            ReportedTimes::Grid { rows: times, .. } => {
                let layout = CellLayout::Grid {
                    rows,
                    times: times.location.0.len(),
                };
                Some(self.index(nodes, chunk, times, layout)?)
            }
            ReportedTimes::OwnExit => None,
        };
        let exit = self.index(nodes, chunk, &chunk.exit, CellLayout::OwnRow { rows })?;
        Ok((grid, exit))
    }

    /// The law of `(h − m, s)` and their rates in one cell, `time` its row of `times`.
    fn scaled_index(
        &self,
        law: &CoefficientLaw,
        chunk: &Chunk,
        times: &Times,
        row: usize,
        time: usize,
    ) -> Result<ScaledIndexCell, String> {
        let mut gradients = Array2::zeros((4, law.mean().len()));
        if let Some((_, block)) = &self.transform {
            for (at, transform) in [(0, &times.transform.level), (2, &times.transform.rate)] {
                gradients.slice_mut(s![at, block.clone()]).assign(&transform.row(time));
            }
        }
        for (at, sign, channel, rows, margin) in [
            (0, -1.0, &self.location, &chunk.location, &times.location_margin),
            (1, 1.0, &self.log_scale, &chunk.log_scale, &times.log_scale_margin),
        ] {
            let [value, rate] = channel.gradients(rows, row, margin.as_ref(), time);
            for (at, gradient) in [(at, value), (at + 2, rate)] {
                gradients
                    .slice_mut(s![at, channel.block.clone()])
                    .assign(&(gradient * sign));
            }
        }
        let offsets = [
            times.transform.level_offset[time]
                - chunk.location.offset[row]
                - times.location.0[time],
            chunk.log_scale.offset[row],
            times.transform.rate_offset[time] - times.location.1[time],
            0.0,
        ];
        let values = gradients.dot(law.mean());
        ScaledIndexCell::new(
            std::array::from_fn(|k| values[k] + offsets[k]),
            &gradients,
            law.covariance(),
        )
    }

    /// The posterior moments of every cell when `(h − m, s)` and their rates are jointly normal.
    fn normal_moments(
        &self,
        law: &CoefficientLaw,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
        integrate_cells(
            plugin,
            &self.reported,
            band_level,
            |rows| Ok((self.chunk(rows)?, gam_solve::quadrature::QuadratureContext::new())),
            |(chunk, quadrature), row, time, band_level| {
                let (times, time) = match (&self.reported, time) {
                    (ReportedTimes::Grid { rows, .. }, Some(time)) => (rows, time),
                    _ => (&chunk.exit, row),
                };
                Ok(self.scaled_index(law, chunk, times, row, time)?.posterior(
                    quadrature,
                    band_level,
                    |index, rate| self.survival_and_density(index, rate),
                )?)
            },
        )
    }

    /// `(S, −dS/dt)` at an index and its rate.
    fn survival_and_density(&self, index: f64, rate: f64) -> Result<(f64, f64), String> {
        let survival = inverse_link_survival_prob_checked(&self.link, index)?;
        // The identity distribution has all its mass on [0, 1].
        let outside = matches!(self.link, InverseLink::Standard(StandardLink::Identity))
            && !(0.0..=1.0).contains(&index);
        if rate == 0.0 || outside {
            return Ok((survival, 0.0));
        }
        let slope = inverse_link_mu_d1_for_inverse_link(&self.link, index)
            .map_err(|error| format!("location-scale density at index {index}: {error}"))?
            .1;
        Ok((survival, slope * rate))
    }
}

impl SurvivalFamily for LocationScaleModel {
    fn plugin(&self) -> Result<SurvivalPredictResult, SurvivalPredictError> {
        let columns = self.reported.columns();
        let node = self.fit.beta.view().insert_axis(Axis(0));
        let chunks = map_row_chunks(self.exit.len(), ROW_CHUNK, |rows| {
            let chunk = self.chunk(rows)?;
            let (grid, exit) = self.tables(&chunk, node)?;
            let table = grid.as_ref().unwrap_or(&exit);
            let mut out = CauseSurfaces::origin(chunk.rows.len(), columns);
            for row in 0..chunk.rows.len() {
                for (column, time) in self.reported.cells().iter().enumerate() {
                    let Some(time) = time else { continue };
                    let cell = table.layout.cell(row, time.column());
                    let (index, rate) = (table.index[[0, cell]], table.rate[[0, cell]]);
                    // Finite wherever the index is, also where the survival itself underflows
                    // (gam#2469).
                    let log_survival =
                        inverse_link_log_survival_checked(&self.link, index).map_err(String::from)?;
                    out.survival[[row, column]] = log_survival.exp();
                    out.cumulative_hazard[[row, column]] = -log_survival;
                    out.hazard[[row, column]] = if rate == 0.0 {
                        0.0
                    } else {
                        rate.signum()
                            * location_scale_hazard_component(index, rate.abs(), &self.link)?
                    };
                }
            }
            out.linear_predictor = exit.index.row(0).to_owned();
            Ok(out)
        })?;
        let mut surfaces = CauseSurfaces::origin(self.exit.len(), columns);
        for (start, part) in chunks {
            surfaces.assign_rows(start, &part);
        }
        Ok(surfaces.into_result(
            self.reported.times(&self.exit),
            SurvivalLikelihoodMode::LocationScale,
        ))
    }

    fn moments(
        &self,
        mode: InferenceCovarianceMode,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
        let law = coefficient_law(&self.fit, mode)?;
        // The identity distribution's density jumps, which no refinement of a rule settles.
        let smooth = !matches!(self.link, InverseLink::Standard(StandardLink::Identity));
        let affine = self.time_wiggle.is_none() && self.link_wiggle.is_none();
        if law.is_normal() && smooth && affine {
            return self.normal_moments(&law, plugin, band_level);
        }
        integrate_family(
            &law,
            plugin,
            band_level,
            true,
            |rows| self.chunk(rows),
            |chunk, nodes| self.tables(chunk, nodes),
            |_, (grid, exit), node, row, values| {
                let table = grid.as_ref().unwrap_or(exit);
                let cells = self.reported.cells();
                for (column, time) in cells.iter().enumerate() {
                    let (survival, density) = match time {
                        None => (1.0, 0.0),
                        Some(time) => {
                            let cell = table.layout.cell(row, time.column());
                            // An index the distribution cannot evaluate leaves the integral
                            // undefined, which the certificate then reports.
                            self.survival_and_density(
                                table.index[[node, cell]],
                                table.rate[[node, cell]],
                            )
                            .unwrap_or((f64::NAN, f64::NAN))
                        }
                    };
                    values[2 * column] = survival;
                    values[2 * column + 1] = density;
                }
                values[2 * cells.len()] = exit.index[[node, row]];
            },
        )
    }
}
