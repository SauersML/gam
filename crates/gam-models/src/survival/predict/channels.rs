//! What an index of a survival family is assembled from, apart from its transform of time: channels of
//! covariate terms, which may vary along follow-up, and monotone wiggles of a value already formed.

use std::ops::Range;

use ndarray::ArrayView1;

use super::surface::*;
use super::*;
use crate::survival::construction::{
    SlopeTimeMarginRows, TimeMarginAbscissa, slope_time_margin_rows,
};
use crate::survival::location_scale::{
    SurvivalCovariateTimeBasis, replay_survival_covariate_channels,
};

/// A monotone wiggle and its place in the joint coefficient vector.
pub(super) struct Wiggle {
    pub(super) knots: Array1<f64>,
    pub(super) degree: usize,
    pub(super) block: Range<usize>,
}

impl Wiggle {
    /// `(w, w')` at every entry of `at` under the joint coefficients `node`.
    pub(super) fn value_and_slope(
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

/// A block of covariate terms, tensored with a margin in time when it varies along follow-up.
pub(super) struct Channel {
    pub(super) design: DesignMatrix,
    pub(super) offset: Array1<f64>,
    pub(super) margin: Option<SurvivalCovariateTimeBasis>,
    pub(super) block: Range<usize>,
}

/// A channel's covariate rows of one chunk.
pub(super) struct ChannelRows {
    pub(super) design: Array2<f64>,
    pub(super) offset: Array1<f64>,
}

/// A channel at a block of coefficient nodes.
pub(super) enum ChannelTable {
    /// Node × data row.
    Static(Array2<f64>),
    /// The value and its time derivative, node × cell.
    Varying(Array2<f64>, Array2<f64>),
}

impl ChannelTable {
    #[inline]
    pub(super) fn at(&self, node: usize, row: usize, cell: usize) -> (f64, f64) {
        match self {
            Self::Static(value) => (value[[node, row]], 0.0),
            Self::Varying(value, rate) => (value[[node, cell]], rate[[node, cell]]),
        }
    }
}

impl Channel {
    /// The channel whose coefficients begin at `start` of the joint vector.
    pub(super) fn new(
        req: &SurvivalPredictRequest<'_>,
        saved: &Option<TermCollectionSpec>,
        name: &str,
        offset: &Array1<f64>,
        margin: Option<SurvivalCovariateTimeBasis>,
        start: usize,
    ) -> Result<Self, SurvivalPredictError> {
        let (design, offset) = covariate_block(req, saved, name, offset)?;
        let margin_width = margin
            .as_ref()
            .map_or(1, |margin| margin.knots.len().saturating_sub(margin.degree + 1));
        Ok(Self {
            block: start..start + design.ncols() * margin_width,
            design,
            offset,
            margin,
        })
    }

    /// Refuse a model whose coefficients for the channels that end with this one are not `block`.
    pub(super) fn require_end(
        &self,
        name: &str,
        block: &Range<usize>,
    ) -> Result<(), SurvivalPredictError> {
        if self.block.end == block.end {
            return Ok(());
        }
        Err(SurvivalPredictError::IncompatibleSchema {
            reason: format!(
                "the saved {name} has {} coefficients but its design has {} columns",
                block.len(),
                self.block.end - block.start
            ),
        })
    }

    pub(super) fn rows(&self, rows: Range<usize>) -> Result<ChannelRows, SurvivalPredictError> {
        Ok(ChannelRows {
            design: design_rows(&self.design, rows.clone())?,
            offset: self.offset.slice(s![rows]).to_owned(),
        })
    }

    /// The channel over one window per row.
    pub(super) fn window(&self, entry: &Array1<f64>, exit: &Array1<f64>) -> Result<EntryExitBlock, String> {
        let replay = replay_survival_covariate_channels(
            &self.design,
            &self.offset,
            entry,
            exit,
            self.margin.as_ref(),
            "saved survival",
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

    pub(super) fn margin_rows(&self, times: &[f64]) -> Result<Option<SlopeTimeMarginRows>, String> {
        self.margin
            .as_ref()
            .map(|margin| {
                slope_time_margin_rows(margin, ArrayView1::from(times), TimeMarginAbscissa::Exit)
            })
            .transpose()
    }

    /// The gradients of the channel and of its time derivative in its coefficients.
    pub(super) fn gradients(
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

    pub(super) fn table(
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
pub(super) enum CellLayout {
    /// Every data row at each of `times` shared times.
    Grid { rows: usize, times: usize },
    /// Every data row at its own time.
    OwnRow { rows: usize },
}

impl CellLayout {
    pub(super) fn cells(self) -> usize {
        match self {
            Self::Grid { rows, times } => rows * times,
            Self::OwnRow { rows } => rows,
        }
    }

    pub(super) fn cell(self, row: usize, column: usize) -> usize {
        match self {
            Self::Grid { times, .. } => row * times + column,
            Self::OwnRow { .. } => row,
        }
    }

    /// `(cell, data row, time row)` in cell order.
    pub(super) fn iter(self) -> impl Iterator<Item = (usize, usize, usize)> {
        (0..self.cells()).map(move |cell| match self {
            Self::Grid { times, .. } => (cell, cell / times, cell % times),
            Self::OwnRow { .. } => (cell, cell, cell),
        })
    }
}
