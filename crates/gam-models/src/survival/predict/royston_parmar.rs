//! Royston-Parmar survival surfaces on designs assembled once.
//!
//! The log cumulative hazard of a transformation or Weibull fit is affine in its coefficients
//! and additive in time and covariates,
//!
//! ```text
//!   log H(t | x) = a(t) + b(x),   a(t) = B(t)·θ + o(t),   b(x) = x·β + o(x),
//! ```
//!
//! with `θ` the time and time-wiggle coefficients. `B(t)` and `o(t)` read neither the row nor
//! the coefficients, so a prediction builds them once for all its times. A coefficient vector
//! then costs two matrix-vector products and one pass over the cells, which is what lets a
//! posterior rule visit tens of thousands of them.

use super::*;
use crate::survival::location_scale::{
    SURVIVAL_ROW_PARALLEL_CHUNK, certified_index_mixture_bands,
};
use ndarray::{ArrayView1, Axis, concatenate};

/// The time half `a(t)` of a Royston-Parmar log cumulative hazard, and its rate `a'(t)`, at a
/// list of times: one row per time.
pub(super) struct RoystonParmarTimeRows {
    value: Array2<f64>,
    slope: Array2<f64>,
    value_offset: Array1<f64>,
    slope_offset: Array1<f64>,
    basisname: String,
}

impl RoystonParmarTimeRows {
    /// The rows of `model`'s saved time basis at `times`, with the columns of `timewiggle` after
    /// the basis's own.
    ///
    /// The basis is centred at the saved time anchor, as every fit centres its time design, so
    /// the saved coefficients are the centred ones: read against the uncentred basis they shift
    /// `log H` by the constant `B(anchor)·θ` (gam#2705).
    ///
    /// A Weibull fit without a time wiggle carries its whole baseline in the coefficients of
    /// `[1, log t]`. The Weibull scale and shape saved beside them only report that baseline, so
    /// they are not an offset here: adding them would count the baseline twice (gam#897).
    pub(super) fn build(
        model: &SavedModel,
        likelihood_mode: SurvivalLikelihoodMode,
        times: &Array1<f64>,
        timewiggle: Option<&SavedBaselineTimeWiggleRuntime>,
    ) -> Result<Self, SurvivalPredictError> {
        let time_cfg = load_survival_time_basis_config_from_model(model)?;
        // The likelihood's entry half is not predicted, so each time enters at itself.
        let mut basis = build_survival_time_basis(times, times, time_cfg, None)?;
        let weibull = likelihood_mode == SurvivalLikelihoodMode::Weibull;
        if !weibull && timewiggle.is_none() {
            require_structural_survival_time_basis(&basis.basisname, "saved survival prediction")?;
        }
        if basis.x_exit_time.ncols() > 0 {
            let anchor = model
                .survival_time_anchor
                .ok_or_else(|| "saved survival model missing survival_time_anchor".to_string())?;
            let resolved = resolved_survival_time_basis_config_from_build(
                &basis.basisname,
                basis.degree,
                basis.knots.as_ref(),
                basis.keep_cols.as_ref(),
            )?;
            let anchor_row = evaluate_survival_time_basis_row(anchor, &resolved)?;
            center_survival_time_designs_at_anchor(
                &mut basis.x_entry_time,
                &mut basis.x_exit_time,
                &anchor_row,
            )?;
        }
        let baseline_cfg = if weibull && timewiggle.is_none() {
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
        let (_, value_offset, slope_offset) = build_survival_time_offsets_for_likelihood(
            times,
            times,
            &baseline_cfg,
            likelihood_mode,
            None,
        )?;
        let mut value = basis
            .x_exit_time
            .try_to_dense_by_chunks("survival prediction time rows")?;
        let mut slope = basis
            .x_derivative_time
            .try_to_dense_by_chunks("survival prediction time-derivative rows")?;
        if let Some(runtime) = timewiggle {
            let knots = Array1::from_vec(runtime.knots.clone());
            let wiggle = monotone_wiggle_basis_with_derivative_order(
                value_offset.view(),
                &knots,
                runtime.degree,
                0,
            )?;
            if wiggle.ncols() != runtime.beta.len() {
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "survival RP timewiggle design mismatch: rebuilt {} columns but runtime \
                         expects {}",
                        wiggle.ncols(),
                        runtime.beta.len()
                    ),
                });
            }
            let wiggle_slope = build_survival_timewiggle_derivative_design(
                &value_offset,
                &slope_offset,
                &knots,
                runtime.degree,
            )?;
            value = concatenate![Axis(1), value, wiggle];
            slope = concatenate![Axis(1), slope, wiggle_slope];
        }
        Ok(Self {
            value,
            slope,
            value_offset,
            slope_offset,
            basisname: basis.basisname,
        })
    }

    /// The number of time coefficients `θ`, which lead the coefficient block.
    pub(super) fn width(&self) -> usize {
        self.value.ncols()
    }

    /// Refuse a coefficient block that is not `θ` followed by `covariates` coefficients.
    pub(super) fn require_coefficients(
        &self,
        coefficients: usize,
        covariates: usize,
    ) -> Result<(), SurvivalPredictError> {
        let columns = self.width() + covariates;
        if coefficients == columns {
            return Ok(());
        }
        let hint = stale_weibull_time_basis_hint(&self.basisname, coefficients == columns + 1);
        Err(SurvivalPredictError::IncompatibleSchema {
            reason: format!(
                "survival RP coefficient mismatch: beta has {coefficients} entries but design has \
                 {columns} columns{hint}"
            ),
        })
    }

    /// `(a(t), a'(t))` at every time.
    pub(super) fn evaluate(&self, theta: ArrayView1<'_, f64>) -> (Array1<f64>, Array1<f64>) {
        (
            self.value.dot(&theta) + &self.value_offset,
            self.slope.dot(&theta) + &self.slope_offset,
        )
    }

    /// `Σ_j |B_j(t) θ_j| + |o(t)|` at every time: what the rounding of `a(t)` is relative to.
    pub(super) fn magnitude(&self, theta: ArrayView1<'_, f64>) -> Array1<f64> {
        self.value.mapv(f64::abs).dot(&theta.mapv(f64::abs)) + &self.value_offset.mapv(f64::abs)
    }
}

/// Every cell of one Royston-Parmar prediction as a function of the coefficients alone.
///
/// Cell `row·t_cols + column` is the published surface at `(row, column)`, and cell
/// `rows·t_cols + row` the row's linear predictor at its own exit time.
pub(super) struct RoystonParmarSurface {
    time_rows: RoystonParmarTimeRows,
    covariates: DesignMatrix,
    covariate_offset: Array1<f64>,
    t_cols: usize,
    /// `(row, time column, cell)` of every published cell after the time origin, by row.
    cells: Vec<(usize, usize, usize)>,
    /// The time row each entry of `cells` reads.
    cell_time_rows: Vec<usize>,
    /// The time row of the first row's exit time. The other rows' follow in order.
    first_exit: usize,
}

impl RoystonParmarSurface {
    /// The cells of rows leaving at `exits`, at every time of `grid`, or at each row's own exit
    /// time without one. `time_rows` builds the time half at the times it is given.
    pub(super) fn new(
        grid: Option<&[f64]>,
        exits: &Array1<f64>,
        covariates: DesignMatrix,
        covariate_offset: Array1<f64>,
        time_rows: impl FnOnce(&Array1<f64>) -> Result<RoystonParmarTimeRows, SurvivalPredictError>,
    ) -> Result<Self, SurvivalPredictError> {
        let mut times = Vec::new();
        // Every subject is alive at the time origin, so a column there reads no time row.
        let mut columns = Vec::new();
        for &time in grid.unwrap_or_default() {
            if time > 0.0 {
                columns.push(Some(times.len()));
                times.push(time);
            } else {
                columns.push(None);
            }
        }
        let first_exit = times.len();
        times.extend(exits.iter().copied());
        let t_cols = if grid.is_some() { columns.len() } else { 1 };
        let mut cells = Vec::with_capacity(exits.len() * t_cols);
        let mut cell_time_rows = Vec::with_capacity(exits.len() * t_cols);
        for row in 0..exits.len() {
            for column in 0..t_cols {
                let time_row = if grid.is_some() {
                    columns[column]
                } else {
                    Some(first_exit + row)
                };
                if let Some(time_row) = time_row {
                    cells.push((row, column, row * t_cols + column));
                    cell_time_rows.push(time_row);
                }
            }
        }
        Ok(Self {
            time_rows: time_rows(&Array1::from_vec(times))?,
            covariates,
            covariate_offset,
            t_cols,
            cells,
            cell_time_rows,
            first_exit,
        })
    }

    fn n_rows(&self) -> usize {
        self.covariate_offset.len()
    }

    /// `a(t)` and `a'(t)` at every time row, and `b(x)` at every covariate row.
    fn halves(&self, beta: &Array1<f64>) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
        let (theta, covariate_beta) = beta.view().split_at(Axis(0), self.time_rows.width());
        let (value, slope) = self.time_rows.evaluate(theta);
        let shift = self.covariates.dot(&covariate_beta.to_owned()) + &self.covariate_offset;
        (value, slope, shift)
    }

    /// Every cell at the coefficients `beta`. A cell at the time origin is `S = 1` with no hazard.
    fn node_cells(&self, beta: &Array1<f64>) -> Result<SurvivalNodeCells, String> {
        let (value, slope, shift) = self.halves(beta);
        let surface_width = self.n_rows() * self.t_cols;
        let mut cells = SurvivalNodeCells {
            eta: Array1::zeros(surface_width + self.n_rows()),
            log_survival: Array1::zeros(surface_width + self.n_rows()),
            hazard: Array1::zeros(surface_width + self.n_rows()),
        };
        let exits = (0..self.n_rows()).map(|row| (row, surface_width + row, self.first_exit + row));
        let surface = self
            .cells
            .iter()
            .zip(&self.cell_time_rows)
            .map(|(&(row, _, cell), &time_row)| (row, cell, time_row));
        for (row, cell, time_row) in surface.chain(exits) {
            let eta = value[time_row] + shift[row];
            let (cumulative_hazard, hazard) =
                royston_parmar_survival_hazard_components(eta, slope[time_row])?;
            cells.eta[cell] = eta;
            cells.log_survival[cell] = -cumulative_hazard;
            cells.hazard[cell] = hazard;
        }
        Ok(cells)
    }

    /// The plug-in surfaces at `beta`, published at `times`.
    pub(super) fn plugin(
        &self,
        beta: &Array1<f64>,
        times: Vec<f64>,
        likelihood_mode: SurvivalLikelihoodMode,
    ) -> Result<SurvivalPredictResult, SurvivalPredictError> {
        self.time_rows
            .require_coefficients(beta.len(), self.covariates.ncols())?;
        let node = self.node_cells(beta)?;
        let shape = (self.n_rows(), self.t_cols);
        let mut survival = Array2::ones(shape);
        let mut cumulative_hazard = Array2::zeros(shape);
        let mut hazard = Array2::zeros(shape);
        for &(row, column, cell) in &self.cells {
            survival[[row, column]] = node.log_survival[cell].exp();
            cumulative_hazard[[row, column]] = -node.log_survival[cell];
            hazard[[row, column]] = node.hazard[cell];
        }
        Ok(SurvivalPredictResult {
            times,
            hazard,
            survival,
            cumulative_hazard,
            linear_predictor: node.eta.slice(s![self.n_rows() * self.t_cols..]).to_owned(),
            likelihood_mode,
            survival_se: None,
            eta_se: None,
            covariance_source: None,
            // This IS the plug-in prediction; `survival` carries it.
            survival_plugin: None,
            survival_lower: None,
            survival_upper: None,
        })
    }

    /// Each row's linear-predictor cell.
    fn eta_cells(&self) -> Vec<usize> {
        let surface_width = self.n_rows() * self.t_cols;
        (surface_width..surface_width + self.n_rows()).collect()
    }

    /// The posterior moments of every cell under the fit's cone-truncated law, whose monotone
    /// I-spline baseline is the cone `θ_j ≥ 0` (gam#3575), certified as the location-scale
    /// surfaces are ([`truncated_survival_surface_moments`]), with the central survival band at
    /// `band_level` when one is asked for.
    pub(super) fn truncated_moments(
        &self,
        draws: &TruncatedCoefficientDraws,
        fit: &UnifiedFitResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, String> {
        let mut moments = truncated_survival_surface_moments(
            draws,
            fit,
            &|node: &UnifiedFitResult| self.node_cells(&node.beta),
            &self.cells,
            &self.eta_cells(),
            self.t_cols,
        )?;
        if let Some(level) = band_level {
            moments.survival_band = Some(self.truncated_band(draws, level)?);
        }
        Ok(moments)
    }

    /// The central survival band of every published cell under the cone-truncated law (gam#3560).
    ///
    /// A cell's index `w = log H = g·c + o` is affine in the coefficients `c`, and given a node's
    /// constraint-normal coordinates they are exactly `N(c_u, L Lᵀ)`, with `c_u` the node's
    /// conditional centre and `L` the same residual factor at every node. So
    /// `w | u ~ N(g·c_u + o, ‖gᵀL‖²)`, and the cell's law is the normal mixture
    /// [`certified_index_mixture_bands`] inverts. The survival `exp(−exp(w))` is decreasing in
    /// `w`, so the band is the image of the index interval in reverse order. Cells are taken a
    /// chunk at a time, because the mixture holds every cell's law at every node. A cell at the
    /// time origin is `S = 1` exactly, and its band is that point.
    fn truncated_band(
        &self,
        draws: &TruncatedCoefficientDraws,
        level: f64,
    ) -> Result<Array2<(f64, f64)>, String> {
        let p_time = self.time_rows.width();
        let factor = draws.residual_factor();
        let mut band = Array2::from_elem((self.n_rows(), self.t_cols), (1.0, 1.0));
        for (cells, time_rows) in self
            .cells
            .chunks(SURVIVAL_ROW_PARALLEL_CHUNK)
            .zip(self.cell_time_rows.chunks(SURVIVAL_ROW_PARALLEL_CHUNK))
        {
            // One row of the affine map per cell: `g` and `o`. Cells run by row, so a chunk's
            // rows are contiguous.
            let (first_row, last_row) = (cells[0].0, cells[cells.len() - 1].0);
            let covariates = self
                .covariates
                .try_row_chunk(first_row..last_row + 1)
                .map_err(|error| format!("survival band covariate rows: {error}"))?;
            let mut design = Array2::<f64>::zeros((cells.len(), factor.nrows()));
            let mut offset = Array1::<f64>::zeros(cells.len());
            for (slot, (&(row, _, _), &time_row)) in cells.iter().zip(time_rows).enumerate() {
                design
                    .slice_mut(s![slot, ..p_time])
                    .assign(&self.time_rows.value.row(time_row));
                design
                    .slice_mut(s![slot, p_time..])
                    .assign(&covariates.row(row - first_row));
                offset[slot] = self.time_rows.value_offset[time_row] + self.covariate_offset[row];
            }
            let spread: Vec<f64> = design
                .dot(factor)
                .rows()
                .into_iter()
                .map(|load| load.dot(&load).sqrt())
                .collect();
            // The tangent is integrated exactly in `spread`; the node's own tangent coordinates
            // only repeat its conditional centre.
            let node_index = |normal_coordinates: &Array1<f64>,
                              tangent: &[f64]|
             -> Result<Vec<(f64, f64)>, String> {
                if tangent.len() != factor.ncols() {
                    return Err(format!(
                        "truncated-law survival band: node has {} tangent coordinates, the law \
                         has {}",
                        tangent.len(),
                        factor.ncols()
                    ));
                }
                let mean = design.dot(&draws.conditional_center(normal_coordinates)?) + &offset;
                Ok(mean.into_iter().zip(spread.iter().copied()).collect())
            };
            let intervals =
                certified_index_mixture_bands(draws.rule(), cells.len(), level, &node_index)?;
            for (&(row, column, _), &index) in cells.iter().zip(&intervals) {
                band[[row, column]] = survival_band_of_log_cumulative_hazard(index);
            }
        }
        Ok(band)
    }

    /// The posterior moments of every cell under the sigma-point rule's weighted coefficient
    /// `nodes`, with the central survival band at `band_level` when one is asked for.
    ///
    /// A cell's `log H` is linear in the coefficients, so under a normal coefficient law it is
    /// exactly normal, and the band is the image of its central interval at the mean and variance
    /// the rule gives it (gam#3560).
    pub(super) fn sigma_moments(
        &self,
        nodes: &[(Array1<f64>, f64)],
        fit: &UnifiedFitResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, String> {
        let mut moments = sigma_node_surface_moments(
            nodes,
            fit,
            &|node: &UnifiedFitResult| self.node_cells(&node.beta),
            &self.cells,
            &self.eta_cells(),
            self.t_cols,
        )?;
        let Some(level) = band_level else {
            return Ok(moments);
        };
        let z = gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level)?;
        let mut index = vec![PosteriorMoment::EMPTY; self.cells.len()];
        for (beta, weight) in nodes {
            let (value, _, shift) = self.halves(beta);
            for (moment, (&(row, _, _), &time_row)) in index
                .iter_mut()
                .zip(self.cells.iter().zip(&self.cell_time_rows))
            {
                moment.merge(*weight, PosteriorMoment::point(value[time_row] + shift[row]));
            }
        }
        let mut band = Array2::from_elem((self.n_rows(), self.t_cols), (1.0, 1.0));
        for (&(row, column, _), moment) in self.cells.iter().zip(&index) {
            let spread = z * moment.variance().sqrt();
            band[[row, column]] = survival_band_of_log_cumulative_hazard((
                moment.mean() - spread,
                moment.mean() + spread,
            ));
        }
        moments.survival_band = Some(band);
        Ok(moments)
    }
}

/// The survival interval of a `log H` interval: `S = exp(−H)` decreases in `log H`, so the ends
/// swap.
fn survival_band_of_log_cumulative_hazard((low, high): (f64, f64)) -> (f64, f64) {
    ((-high.exp()).exp(), (-low.exp()).exp())
}
