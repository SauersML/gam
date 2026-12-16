//! Joint cause-specific Royston-Parmar prediction: every cause's hazard, survival and cumulative
//! hazard, and the cumulative incidences and overall survival assembled from all of them.
//!
//! The causes share one time basis, one covariate design and one offset, and differ only in
//! their coefficients. [`CompetingRisksDesigns`] assembles the shared half once;
//! [`CompetingRisksChunk::surfaces`] evaluates it at one coefficient vector, the fit's own for
//! the plug-in and each node of the posterior rule for the posterior mean.

use super::*;
use crate::survival::location_scale::SURVIVAL_ROW_PARALLEL_CHUNK;
use ndarray::{ArrayView1, Axis};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::ops::Range;

/// [`predict_competing_risks_survival`]'s posterior-mean prediction with, beside
/// the posterior standard deviations, the central posterior bands of the
/// surfaces [`CompetingRisksBands`] describes, at `level` (gam#3560).
/// `req.with_uncertainty` must be set and `level` must lie strictly inside
/// `(0, 1)`.
pub fn predict_competing_risks_with_band(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: SurvivalPredictionCovarianceMode,
    level: f64,
) -> Result<CompetingRisksPredictResult, SurvivalPredictError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: format!(
                "a competing-risks band needs a level strictly inside (0, 1); got {level}"
            ),
        });
    }
    if !req.with_uncertainty || req.estimand != SurvivalPredictEstimand::PosteriorMean {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: "a competing-risks band describes the posterior law of the posterior-mean \
                     prediction, so it needs with_uncertainty and the posterior-mean estimand"
                .to_string(),
        });
    }
    predict_competing_risks_with_posterior(req, covariance_mode, Some(level))
}

pub fn predict_competing_risks_survival(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: SurvivalPredictionCovarianceMode,
) -> Result<CompetingRisksPredictResult, SurvivalPredictError> {
    if req.estimand == SurvivalPredictEstimand::PosteriorMean || req.with_uncertainty {
        return predict_competing_risks_with_posterior(req, covariance_mode, None);
    }
    let designs = CompetingRisksDesigns::assemble(&req)?;
    let surfaces = designs.plugin()?;
    Ok(designs.into_result(surfaces))
}

/// The published point is the conditional-posterior mean whatever `covariance_mode` names: that
/// governs only the reported uncertainty, so asking for an interval never moves the point
/// (gam#3421).
fn predict_competing_risks_with_posterior(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: SurvivalPredictionCovarianceMode,
    band_level: Option<f64>,
) -> Result<CompetingRisksPredictResult, SurvivalPredictError> {
    let conditional = SurvivalPredictionCovarianceMode::Conditional;
    let covariance_mode = if req.with_uncertainty {
        covariance_mode
    } else {
        conditional
    };
    let designs = CompetingRisksDesigns::assemble(&req)?;
    let plugin = designs.plugin()?;
    let (moments, band_cells) = designs.posterior(covariance_mode, band_level.is_some())?;
    let point = if req.estimand == SurvivalPredictEstimand::Plugin {
        plugin
    } else if covariance_mode == conditional {
        moments.means()
    } else {
        designs.posterior(conditional, false)?.0.means()
    };
    let causes = designs.causes();
    let mut result = designs.into_result(point);
    if req.with_uncertainty {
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
                .map(Some)
        };
        result.hazard_se = errors(&moments.hazard, "hazard")?;
        result.survival_se = errors(&moments.survival, "survival")?;
        result.cumulative_hazard_se = errors(&moments.cumulative_hazard, "cumulative hazard")?;
        result.cif_se = errors(&moments.cif, "cumulative incidence")?;
        result.overall_survival_se = Some(posterior_standard_errors(
            &moments.overall_survival,
            "competing-risks overall survival",
        )?);
        result.eta_se = moments
            .linear_predictor
            .iter()
            .enumerate()
            .map(|(cause, moments)| {
                posterior_standard_errors(
                    moments,
                    &format!("competing-risks linear predictor cause {}", cause + 1),
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)?;
        result.covariance_source = Some(covariance_mode);
    }
    if let (Some(level), Some(cells)) = (band_level, &band_cells) {
        result.bands = Some(competing_risks_bands(cells, causes, level)?);
    }
    Ok(result)
}

/// Subintervals the Aalen-Johansen assembly puts between consecutive requested times.
///
/// Its increment `ΔF_k = S(t_{j−1})·(1 − exp(−ΔH))·ΔH_k/ΔH` takes the ratio `h_k/h` constant
/// within an interval. On the requested grid alone that made the incidence at a time depend on
/// which other times were asked for (gam#1385).
const CIF_REFINE_SUBINTERVALS: usize = 32;

/// One value per cell of a joint cause-specific prediction: a surface at one coefficient vector
/// (`T = f64`) or its moments over a posterior rule. Causes are the outer index and rows the
/// first axis.
#[derive(Clone)]
struct CauseSurfaces<T> {
    hazard: Vec<Array2<T>>,
    survival: Vec<Array2<T>>,
    cumulative_hazard: Vec<Array2<T>>,
    cif: Vec<Array2<T>>,
    overall_survival: Array2<T>,
    linear_predictor: Vec<Array1<T>>,
}

impl<T: Clone> CauseSurfaces<T> {
    fn filled(causes: usize, rows: usize, times: usize, value: T) -> Self {
        let surface = Array2::from_elem((rows, times), value.clone());
        let surfaces = vec![surface.clone(); causes];
        Self {
            hazard: surfaces.clone(),
            survival: surfaces.clone(),
            cumulative_hazard: surfaces.clone(),
            cif: surfaces,
            overall_survival: surface,
            linear_predictor: vec![Array1::from_elem(rows, value); causes],
        }
    }

    /// The surfaces of consecutive row chunks as one.
    fn stack(chunks: &[Self]) -> Result<Self, String> {
        fn rows<T: Clone, D: ndarray::Dimension + ndarray::RemoveAxis>(
            parts: Vec<ndarray::ArrayView<'_, T, D>>,
        ) -> Result<ndarray::Array<T, D>, String> {
            ndarray::concatenate(Axis(0), &parts)
                .map_err(|error| format!("competing-risks row chunks do not stack: {error}"))
        }
        let causes = chunks.first().map_or(0, |chunk| chunk.hazard.len());
        let surfaces = |of: fn(&Self) -> &Vec<Array2<T>>| {
            (0..causes)
                .map(|cause| rows(chunks.iter().map(|chunk| of(chunk)[cause].view()).collect()))
                .collect::<Result<Vec<_>, String>>()
        };
        Ok(Self {
            hazard: surfaces(|chunk| &chunk.hazard)?,
            survival: surfaces(|chunk| &chunk.survival)?,
            cumulative_hazard: surfaces(|chunk| &chunk.cumulative_hazard)?,
            cif: surfaces(|chunk| &chunk.cif)?,
            overall_survival: rows(
                chunks
                    .iter()
                    .map(|chunk| chunk.overall_survival.view())
                    .collect(),
            )?,
            linear_predictor: (0..causes)
                .map(|cause| {
                    rows(
                        chunks
                            .iter()
                            .map(|chunk| chunk.linear_predictor[cause].view())
                            .collect(),
                    )
                })
                .collect::<Result<Vec<_>, String>>()?,
        })
    }
}

impl CauseSurfaces<PosteriorMoment> {
    /// Merge one posterior node's surfaces at its weight.
    fn merge(&mut self, weight: f64, node: &CauseSurfaces<f64>) {
        fn merge<D: ndarray::Dimension>(
            moments: &mut ndarray::Array<PosteriorMoment, D>,
            values: &ndarray::Array<f64, D>,
            weight: f64,
        ) {
            ndarray::Zip::from(moments)
                .and(values)
                .for_each(|moment, &value| moment.merge(weight, PosteriorMoment::point(value)));
        }
        for (moments, values) in [
            (&mut self.hazard, &node.hazard),
            (&mut self.survival, &node.survival),
            (&mut self.cumulative_hazard, &node.cumulative_hazard),
            (&mut self.cif, &node.cif),
        ] {
            for (moments, values) in moments.iter_mut().zip(values) {
                merge(moments, values, weight);
            }
        }
        merge(&mut self.overall_survival, &node.overall_survival, weight);
        for (moments, values) in self.linear_predictor.iter_mut().zip(&node.linear_predictor) {
            merge(moments, values, weight);
        }
    }

    /// The posterior mean of every cell, with probabilities held to `[0, 1]` against the
    /// rounding of the weighted mean.
    fn means(&self) -> CauseSurfaces<f64> {
        let means = |surfaces: &[Array2<PosteriorMoment>]| {
            surfaces.iter().map(posterior_moment_means).collect::<Vec<_>>()
        };
        let probability = |moments: &Array2<PosteriorMoment>| {
            moments.map(|moment| moment.mean().clamp(0.0, 1.0))
        };
        CauseSurfaces {
            hazard: means(&self.hazard),
            survival: self.survival.iter().map(probability).collect(),
            cumulative_hazard: means(&self.cumulative_hazard),
            cif: self.cif.iter().map(probability).collect(),
            overall_survival: probability(&self.overall_survival),
            linear_predictor: self
                .linear_predictor
                .iter()
                .map(posterior_moment_means)
                .collect(),
        }
    }
}

/// The time columns a prediction on an explicit grid shares between its rows.
struct SharedCurve {
    /// The requested times and the refinement between them, strictly increasing from the first
    /// time after the origin or, when it was requested, from the origin.
    refined: Array1<f64>,
    /// Leading entries of `refined` at the time origin, where `H = 0` and no row is read.
    origin: usize,
    /// The entry of `refined` each requested time reads, in request order.
    published: Vec<usize>,
    /// The time half at `refined[origin..]`.
    time_rows: RoystonParmarTimeRows,
}

impl SharedCurve {
    /// `grid` may arrive in any order and repeat a time. The assembly is a time-ordered integral,
    /// so the refinement walks the sorted times.
    fn new(
        grid: &[f64],
        time_rows: impl FnOnce(&Array1<f64>) -> Result<RoystonParmarTimeRows, SurvivalPredictError>,
    ) -> Result<Self, SurvivalPredictError> {
        let mut order: Vec<usize> = (0..grid.len()).collect();
        order.sort_by(|&a, &b| grid[a].total_cmp(&grid[b]));
        let mut refined: Vec<f64> = Vec::new();
        let mut published = vec![0; grid.len()];
        let mut previous = 0.0_f64;
        for &index in &order {
            let time = grid[index];
            let gap = time - previous;
            let interior = (1..CIF_REFINE_SUBINTERVALS)
                .map(|step| previous + gap * (step as f64) / (CIF_REFINE_SUBINTERVALS as f64));
            for candidate in interior.chain(std::iter::once(time)) {
                // A repeated time has no gap to fill, and rounding can tie two steps.
                if refined.last().is_none_or(|&last| candidate > last) {
                    refined.push(candidate);
                }
            }
            published[index] = refined.len() - 1;
            previous = time;
        }
        let origin = refined.iter().take_while(|&&time| time <= 0.0).count();
        let time_rows = time_rows(&Array1::from_vec(refined[origin..].to_vec()))?;
        Ok(Self {
            refined: Array1::from_vec(refined),
            origin,
            published,
            time_rows,
        })
    }
}

/// Everything a joint cause-specific prediction reads but the coefficients.
struct CompetingRisksDesigns<'a> {
    model: &'a SavedModel,
    fit: UnifiedFitResult,
    likelihood_mode: SurvivalLikelihoodMode,
    endpoint_names: Vec<String>,
    /// The baseline time wiggle. Its knots are the causes' in common.
    timewiggle: Option<SavedBaselineTimeWiggleRuntime>,
    covariates: DesignMatrix,
    covariate_offset: Array1<f64>,
    exits: Array1<f64>,
    /// `None` when each row is predicted at its own exit time.
    shared: Option<SharedCurve>,
    times: Vec<f64>,
}

impl<'a> CompetingRisksDesigns<'a> {
    fn assemble(req: &SurvivalPredictRequest<'a>) -> Result<Self, SurvivalPredictError> {
        let model = req.model;
        let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
        if !matches!(
            likelihood_mode,
            SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull
        ) {
            return Err(SurvivalPredictError::UnsupportedConfiguration {
                reason: format!(
                    "joint cause-specific prediction supports transformation/weibull survival only; got {}",
                    survival_likelihood_modename(likelihood_mode)
                ),
            });
        }
        let fit = fit_result_from_saved_model_for_prediction(model)?;
        let causes = model
            .survival_cause_count
            .unwrap_or(fit.blocks.len())
            .max(1);
        if causes <= 1 {
            return Err(SurvivalPredictError::MissingFitMetadata {
                reason: "competing-risks survival prediction requires a saved model with at least two causes"
                    .to_string(),
            });
        }
        if fit.blocks.len() != causes {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "saved competing-risks survival fit has {} coefficient blocks but metadata says {causes} causes",
                    fit.blocks.len()
                ),
            });
        }
        let endpoint_names = model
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
        require_survival_time_grid(req.time_grid)?;

        let time_columns = resolve_saved_survival_time_columns(model, req.col_map)?;
        let termspec = resolve_termspec_for_prediction(
            &model.resolved_termspec,
            req.training_headers,
            req.col_map,
            "resolved_termspec",
        )?;
        let clipped = model.axis_clip_to_training_ranges(req.data, req.col_map);
        let covariate_data = clipped.as_ref().map_or(req.data, |data| data.view());
        let design = build_term_collection_design(covariate_data, &termspec)
            .map_err(|e| format!("failed to build competing-risks prediction design: {e}"))?;
        let rows = req.data.nrows();
        if req.primary_offset.len() != rows || req.noise_offset.len() != rows {
            return Err(SurvivalPredictError::InvalidInput {
                reason: format!(
                    "competing-risks prediction offset length mismatch: rows={rows}, offset={}, noise_offset={}",
                    req.primary_offset.len(),
                    req.noise_offset.len()
                ),
            });
        }
        let covariate_offset = design
            .compose_offset(
                req.primary_offset.view(),
                "competing-risks prediction covariate block",
            )
            .map_err(|error| error.to_string())?;
        let exits = (0..rows)
            .map(|row| {
                normalize_survival_time_pair(
                    time_columns.row_entry_time(req.data, row),
                    req.data[[row, time_columns.exit_col]],
                    row,
                )
                .map(|(_, exit)| exit)
            })
            .collect::<Result<Array1<f64>, String>>()?;

        let timewiggles = saved_cause_specific_timewiggles(model, &fit, causes)?;
        let timewiggle = timewiggles[0].clone();
        let shared = req
            .time_grid
            .map(|grid| {
                SharedCurve::new(grid, |times| {
                    RoystonParmarTimeRows::build(model, likelihood_mode, times, timewiggle.as_ref())
                })
            })
            .transpose()?;
        let times = req.time_grid.map_or_else(|| exits.to_vec(), <[f64]>::to_vec);
        Ok(Self {
            model,
            fit,
            likelihood_mode,
            endpoint_names,
            timewiggle,
            covariates: design.design,
            covariate_offset,
            exits,
            shared,
            times,
        })
    }

    fn causes(&self) -> usize {
        self.endpoint_names.len()
    }

    /// `evaluate` over consecutive row chunks. A row predicted at its own exit time refines its
    /// own follow-up, so the time rows of a whole request would grow with its rows; a chunk's do
    /// not.
    fn by_row_chunk<T: Send>(
        &self,
        evaluate: impl Fn(&CompetingRisksChunk<'_>) -> Result<T, SurvivalPredictError> + Sync,
    ) -> Result<Vec<T>, SurvivalPredictError> {
        let rows = self.exits.len();
        (0..rows.div_ceil(SURVIVAL_ROW_PARALLEL_CHUNK))
            .into_par_iter()
            .map(|chunk| {
                let start = chunk * SURVIVAL_ROW_PARALLEL_CHUNK;
                let end = (start + SURVIVAL_ROW_PARALLEL_CHUNK).min(rows);
                evaluate(&CompetingRisksChunk::new(self, start..end)?)
            })
            .collect()
    }

    /// The law at the fit's own coefficients. Its causes' cumulative hazards must not fall.
    fn plugin(&self) -> Result<CauseSurfaces<f64>, SurvivalPredictError> {
        let chunks = self.by_row_chunk(|chunk| chunk.surfaces(&self.fit.beta))?;
        let surfaces = CauseSurfaces::stack(&chunks)?;
        for (cause, hazard) in surfaces.hazard.iter().enumerate() {
            if let Some(((row, time), hazard)) =
                hazard.indexed_iter().find(|(_, hazard)| **hazard < 0.0)
            {
                return Err(decreasing_survival_refusal(format!(
                    "endpoint {cause} hazard dH/dt={hazard:.6e} < 0 at row {row}, time column {time}"
                )));
            }
        }
        Ok(surfaces)
    }

    /// Every cell's moments over the sigma-point rule of the `covariance_mode` coefficient law
    /// and, for a banded prediction, the joint law its bands are read off.
    fn posterior(
        &self,
        covariance_mode: SurvivalPredictionCovarianceMode,
        banded: bool,
    ) -> Result<
        (
            CauseSurfaces<PosteriorMoment>,
            Option<Array2<CompetingRisksBandCell>>,
        ),
        SurvivalPredictError,
    > {
        let (posterior_mean, covariance, cone_coords) =
            survival_prediction_posterior_factor(self.model, covariance_mode)?;
        let mut nodes: Vec<(Array1<f64>, f64)> = Vec::new();
        for_each_survival_posterior_node(
            &posterior_mean,
            &covariance,
            &cone_coords,
            |node, weight| {
                nodes.push((node.clone(), weight));
                Ok(())
            },
        )?;
        let causes = self.causes();
        let chunks = self.by_row_chunk(|chunk| {
            let shape = (chunk.rows.len(), chunk.published().len());
            let mut moments =
                CauseSurfaces::filled(causes, shape.0, shape.1, PosteriorMoment::EMPTY);
            let mut band_cells = banded.then(|| {
                Array2::from_elem(
                    shape,
                    CompetingRisksBandCell {
                        coordinates: JointPosteriorMoment::new(2 * causes),
                        resolved: false,
                        at_origin: false,
                    },
                )
            });
            for (node, weight) in &nodes {
                let surfaces = chunk.surfaces(node)?;
                moments.merge(*weight, &surfaces);
                if let Some(cells) = band_cells.as_mut() {
                    merge_band_cells(cells, &surfaces, *weight, chunk.rows.start)?;
                }
            }
            Ok((moments, band_cells))
        })?;
        let (moments, band_cells): (Vec<_>, Vec<_>) = chunks.into_iter().unzip();
        let band_cells = band_cells
            .into_iter()
            .collect::<Option<Vec<Array2<CompetingRisksBandCell>>>>()
            .filter(|_| banded)
            .map(|cells| {
                let views: Vec<_> = cells.iter().map(|chunk| chunk.view()).collect();
                ndarray::concatenate(Axis(0), &views)
                    .map_err(|error| format!("competing-risks band chunks do not stack: {error}"))
            })
            .transpose()?;
        Ok((CauseSurfaces::stack(&moments)?, band_cells))
    }

    fn into_result(self, surfaces: CauseSurfaces<f64>) -> CompetingRisksPredictResult {
        CompetingRisksPredictResult {
            times: self.times,
            endpoint_names: self.endpoint_names,
            hazard: surfaces.hazard,
            survival: surfaces.survival,
            cumulative_hazard: surfaces.cumulative_hazard,
            cif: surfaces.cif,
            overall_survival: surfaces.overall_survival,
            linear_predictor: surfaces.linear_predictor,
            likelihood_mode: self.likelihood_mode,
            covariance_source: None,
            hazard_se: None,
            survival_se: None,
            cumulative_hazard_se: None,
            cif_se: None,
            overall_survival_se: None,
            eta_se: None,
            bands: None,
        }
    }
}

/// Merge one posterior node into the joint law of every cause's log cumulative hazard and its
/// rate, which the bands are read off (gam#3560). `first_row` is the request row of the chunk's
/// first.
fn merge_band_cells(
    cells: &mut Array2<CompetingRisksBandCell>,
    node: &CauseSurfaces<f64>,
    weight: f64,
    first_row: usize,
) -> Result<(), SurvivalPredictError> {
    let causes = node.hazard.len();
    let mut coordinates = vec![0.0_f64; 2 * causes];
    for ((row, time), cell) in cells.indexed_iter_mut() {
        let mut at_origin = false;
        for cause in 0..causes {
            let cumulative_hazard = node.cumulative_hazard[cause][[row, time]];
            let hazard = node.hazard[cause][[row, time]];
            if cumulative_hazard == 0.0 {
                at_origin = true;
                continue;
            }
            if !(cumulative_hazard.is_finite() && cumulative_hazard > 0.0 && hazard.is_finite()) {
                return Err(SurvivalPredictError::NumericalFailure {
                    reason: format!(
                        "competing-risks band node at cause {}, row {}, time column {time} has \
                         cumulative hazard {cumulative_hazard} and hazard {hazard}",
                        cause + 1,
                        first_row + row
                    ),
                });
            }
            coordinates[cause] = cumulative_hazard.ln();
            coordinates[causes + cause] = hazard / cumulative_hazard;
        }
        if at_origin {
            cell.at_origin = true;
        } else {
            cell.coordinates.merge_point(weight, &coordinates);
            cell.resolved = true;
        }
    }
    Ok(())
}

/// [`CompetingRisksDesigns`] over a range of rows, with their covariate rows in memory.
struct CompetingRisksChunk<'a> {
    designs: &'a CompetingRisksDesigns<'a>,
    rows: Range<usize>,
    covariates: Array2<f64>,
    covariate_magnitudes: Array2<f64>,
    /// The time half at each row's exit time, or, without a shared curve, at the
    /// [`CIF_REFINE_SUBINTERVALS`] equal steps of each row's follow-up, ending on its exit time.
    own: RoystonParmarTimeRows,
}

impl<'a> CompetingRisksChunk<'a> {
    fn new(
        designs: &'a CompetingRisksDesigns<'a>,
        rows: Range<usize>,
    ) -> Result<Self, SurvivalPredictError> {
        let covariates = designs
            .covariates
            .try_row_chunk(rows.clone())
            .map_err(|error| format!("competing-risks covariate rows: {error}"))?;
        let exits = designs.exits.slice(s![rows.clone()]);
        let times = if designs.shared.is_some() {
            exits.to_owned()
        } else {
            exits
                .iter()
                .flat_map(|&exit| {
                    (1..=CIF_REFINE_SUBINTERVALS)
                        .map(move |step| exit * ((step as f64) / (CIF_REFINE_SUBINTERVALS as f64)))
                })
                .collect()
        };
        let own = RoystonParmarTimeRows::build(
            designs.model,
            designs.likelihood_mode,
            &times,
            designs.timewiggle.as_ref(),
        )?;
        Ok(Self {
            designs,
            rows,
            covariate_magnitudes: covariates.mapv(f64::abs),
            covariates,
            own,
        })
    }

    /// The curve entry each published time column reads.
    fn published(&self) -> Vec<usize> {
        match &self.designs.shared {
            Some(shared) => shared.published.clone(),
            None => vec![CIF_REFINE_SUBINTERVALS - 1],
        }
    }

    /// Every surface of the chunk at the joint coefficient vector `beta`, the causes' blocks in
    /// order.
    ///
    /// Where a cause's cumulative hazard falls, its hazard is the negative `dH/dt` it is, so a
    /// posterior rule's sums stay the derivatives of its sums (gam#3575); the publisher refuses
    /// the curve it publishes.
    fn surfaces(&self, beta: &Array1<f64>) -> Result<CauseSurfaces<f64>, SurvivalPredictError> {
        let designs = self.designs;
        let causes = designs.causes();
        let rows = self.rows.len();
        let published = self.published();
        // The assembly reads the order of its times and never their spacing, so rows with
        // follow-ups of their own share the grid of fractions.
        let assembly_times = match &designs.shared {
            Some(shared) => shared.refined.clone(),
            None => (1..=CIF_REFINE_SUBINTERVALS)
                .map(|step| (step as f64) / (CIF_REFINE_SUBINTERVALS as f64))
                .collect(),
        };
        let columns = assembly_times.len();
        let offsets = designs.covariate_offset.slice(s![self.rows.clone()]);
        let mut out = CauseSurfaces::filled(causes, rows, published.len(), 0.0);
        let mut cumulative = vec![Array2::<f64>::zeros((rows, columns)); causes];
        let mut rounding = cumulative.clone();
        let mut cursor = 0usize;
        for cause in 0..causes {
            let width = designs.fit.blocks[cause].beta.len();
            self.own
                .require_coefficients(width, self.covariates.ncols())?;
            let block = beta.slice(s![cursor..cursor + width]);
            cursor += width;
            let (theta, covariate_beta) = block.split_at(Axis(0), self.own.width());
            let shift = self.covariates.dot(&covariate_beta) + &offsets;
            let shift_magnitude = self
                .covariate_magnitudes
                .dot(&covariate_beta.mapv(f64::abs))
                + &offsets.mapv(f64::abs);
            let own = RoystonParmarCurve::at(&self.own, theta);
            let shared = designs
                .shared
                .as_ref()
                .map(|shared| (shared.origin, RoystonParmarCurve::at(&shared.time_rows, theta)));
            for row in 0..rows {
                // The time half this row's curve reads: a time row per column after the origin.
                let (curve, origin, first) = match &shared {
                    Some((origin, curve)) => (curve, *origin, 0),
                    None => (&own, 0, row * CIF_REFINE_SUBINTERVALS),
                };
                let mut hazards = vec![0.0_f64; columns];
                for column in origin..columns {
                    let time_row = first + column - origin;
                    let eta = curve.value[time_row] + shift[row];
                    let (cumulative_hazard, hazard) =
                        royston_parmar_survival_hazard_components(eta, curve.slope[time_row])?;
                    hazards[column] = hazard;
                    cumulative[cause][[row, column]] = cumulative_hazard;
                    rounding[cause][[row, column]] = cumulative_hazard_rounding_band(
                        cumulative_hazard,
                        width + 2,
                        curve.magnitude[time_row] + shift_magnitude[row],
                    );
                }
                for (time, &column) in published.iter().enumerate() {
                    let cumulative_hazard = cumulative[cause][[row, column]];
                    out.hazard[cause][[row, time]] = hazards[column];
                    out.cumulative_hazard[cause][[row, time]] = cumulative_hazard;
                    out.survival[cause][[row, time]] = (-cumulative_hazard).exp();
                }
                let exit_row = if designs.shared.is_some() {
                    row
                } else {
                    (row + 1) * CIF_REFINE_SUBINTERVALS - 1
                };
                out.linear_predictor[cause][row] = own.value[exit_row] + shift[row];
            }
        }
        let assembled = assemble_competing_risks_cif_from_endpoints_with_rounding(
            assembly_times.view(),
            &cumulative,
            &rounding,
        )
        .map_err(|error| error.to_string())?;
        for (published_surface, refined) in out
            .cif
            .iter_mut()
            .chain(std::iter::once(&mut out.overall_survival))
            .zip(
                assembled
                    .cif
                    .iter()
                    .chain(std::iter::once(&assembled.overall_survival)),
            )
        {
            published_surface.assign(&refined.select(Axis(1), &published));
        }
        Ok(out)
    }
}

/// `a(t)`, `a'(t)` and the magnitude the rounding of `a(t)` is relative to, at one `θ`.
struct RoystonParmarCurve {
    value: Array1<f64>,
    slope: Array1<f64>,
    magnitude: Array1<f64>,
}

impl RoystonParmarCurve {
    fn at(rows: &RoystonParmarTimeRows, theta: ArrayView1<'_, f64>) -> Self {
        let (value, slope) = rows.evaluate(theta);
        Self {
            value,
            slope,
            magnitude: rows.magnitude(theta),
        }
    }
}

/// A bound on the rounding of `H = exp(η)` as evaluated here, for the design rows as built.
///
/// `η` sums `terms` products and offsets of total magnitude `magnitude`, so its forward error is
/// at most `δ = γ_terms · magnitude` (Higham, Lemma 3.1 / inner-product bound). `exp` is accurate
/// to one ulp, so the exact cumulative hazard lies within `(1 + γ₂)·exp(±δ)` of the computed one.
/// The Aalen-Johansen assembly uses it to tell a rounding-level decrease of `H` between two times
/// from a real one (#3529).
fn cumulative_hazard_rounding_band(
    cumulative_hazard: f64,
    terms: usize,
    magnitude: f64,
) -> f64 {
    let predictor_band = gam_linalg::roundoff::accumulation_growth(terms) * magnitude;
    let exp_growth = gam_linalg::roundoff::accumulation_growth(2);
    cumulative_hazard * (predictor_band.exp_m1() * (1.0 + exp_growth) + exp_growth)
}
