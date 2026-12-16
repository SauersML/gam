//! One forecast window: a killed point process integrated over a fixed mesh.
//!
//! Per killed run a window tracks the survival `S(t)` against the marks that
//! kill the run, and the expected count `∫ S(t) E[λ_d(t) | alive] dt` of every
//! mark the run reports.
//!
//! - The mesh runs between the window's breakpoints: its start, the covariate
//!   changes, the times at which a reference normaliser changes slope, and the
//!   last horizon. Horizons are output times. A horizon inside a cell is
//!   reached by the same rule from that cell's start, so the mesh does not
//!   depend on which horizons were requested.
//! - Survival and incidence are one evolution ([`coupled`]): the survival plus
//!   the killing marks' incidences is one, to roundoff, on any mesh.
//! - A window is laid out once per mesh ([`WindowSpec::on_mesh`]) and evaluated
//!   at any parameter state and Gauss-Hermite rule ([`Window::evaluate`]): its
//!   nodes, and the designs there, do not depend on the coefficients. How fine
//!   the mesh and the rule must be is `super::posterior`'s to decide.

use super::chain::{GaussHermite, Grid, SplitDensity, log_sum_exp, product_grid_size};
use super::cohort::{
    CohortNodes, CovariateSegment, EventHistoryCohort, EventHistoryError, MarkKind, SubjectHistory,
    SubjectNodes, cell_rule, expand_nodes, mesh_cells,
};
use super::marginal::{ForwardPass, SubjectInputs, expected_intensities, forward_filter};
use super::predictor::{EventHistoryPredictor, ParameterState};
use gam_terms::smooth::build_term_collection_design;
use ndarray::{Array1, Array2, ArrayView2, s};
use std::sync::Arc;

/// Rows at which a prediction reads the intensities, with every mark's design
/// there.
pub(crate) struct IntensityRows {
    times: Vec<f64>,
    designs: Vec<Arc<Array2<f64>>>,
    offsets: Vec<Array1<f64>>,
}

/// The log baseline intensities `η⁰` and the log normalisers `log M_d(t)` at a
/// set of rows under one parameter state, index `row * marks + d`. There are no
/// normalisers where the baselines are centred on the stationary prior.
pub(crate) struct Intensities {
    eta0: Vec<f64>,
    log_normaliser: Option<Vec<f64>>,
}

impl IntensityRows {
    /// `rows` holds the covariate columns, then time.
    pub(crate) fn new(model: &EventHistoryPredictor, rows: ArrayView2<'_, f64>) -> Result<Self, EventHistoryError> {
        let mut designs = Vec::with_capacity(model.mark_kinds().len());
        let mut offsets = Vec::with_capacity(model.mark_kinds().len());
        for (d, (spec, beta)) in model.document.frozen_specs.iter().zip(&model.fitted.mark_betas).enumerate() {
            let refused = |reason: String| EventHistoryError::Fit { reason: format!("prediction design for mark {d}: {reason}") };
            let design = build_term_collection_design(rows, spec).map_err(|error| refused(error.to_string()))?;
            let dense = design
                .design
                .try_to_dense_arc("event-history prediction design")
                .map_err(|error| refused(error.to_string()))?;
            if dense.ncols() != beta.len() {
                return Err(refused(format!("{} columns for {} coefficients", dense.ncols(), beta.len())));
            }
            designs.push(dense);
            offsets.push(design.affine_offset.clone());
        }
        Ok(Self { times: rows.column(rows.ncols() - 1).to_vec(), designs, offsets })
    }

    pub(crate) fn eta0(&self, state: &ParameterState) -> Vec<f64> {
        let marks = self.designs.len();
        let mut eta0 = vec![0.0; self.times.len() * marks];
        for (d, (design, offset)) in self.designs.iter().zip(&self.offsets).enumerate() {
            for (row, value) in design.dot(&state.mark_betas[d]).iter().enumerate() {
                eta0[row * marks + d] = offset[row] + value;
            }
        }
        eta0
    }

    /// The posterior mean of `exp(η⁰)`, `rows × marks`: `η⁰` is linear in the
    /// coefficients, so the rate is log-normal under their posterior.
    pub(crate) fn mean_rates(&self, model: &EventHistoryPredictor) -> Array2<f64> {
        let marks = self.designs.len();
        let eta0 = self.eta0(&model.fitted);
        let mut rates = Array2::from_shape_fn((self.times.len(), marks), |(row, d)| eta0[row * marks + d]);
        for (d, design) in self.designs.iter().enumerate() {
            let block = model.block_offsets[d]..model.block_offsets[d + 1];
            let covariance = model.document.posterior_covariance.slice(s![block.clone(), block]);
            let spread = design.dot(&covariance);
            for (row, rate) in rates.column_mut(d).iter_mut().enumerate() {
                *rate = (*rate + 0.5 * spread.row(row).dot(&design.row(row))).exp();
            }
        }
        rates
    }

    pub(crate) fn at(&self, state: &ParameterState, stratum: usize) -> Result<Intensities, EventHistoryError> {
        let mut log_normaliser = Vec::new();
        for &t in &self.times {
            log_normaliser.extend(state.risk_set_normaliser_at(stratum, t)?);
        }
        Ok(Intensities {
            eta0: self.eta0(state),
            log_normaliser: (!log_normaliser.is_empty()).then_some(log_normaliser),
        })
    }
}

impl Intensities {
    /// The filter's inputs for a chain of nodes, whose `first_row` is a row of
    /// these.
    pub(crate) fn inputs<'a>(
        &'a self,
        model: &'a EventHistoryPredictor,
        state: &'a ParameterState,
        gh: &'a GaussHermite,
        nodes: &'a SubjectNodes,
    ) -> SubjectInputs<'a, f64> {
        let marks = state.mark_betas.len();
        let rows = nodes.first_row * marks..(nodes.first_row + nodes.len()) * marks;
        SubjectInputs {
            nodes,
            eta0: &self.eta0[rows.clone()],
            loadings: &state.loadings,
            rates: &state.rates,
            time_scale: model.document.time_scale,
            gh,
            continuation_gap: 0.0,
            designs: None,
            log_normaliser: self.log_normaliser.as_ref().map(|values| &values[rows]),
        }
    }
}

/// One history's filter nodes, `refinement` mesh rungs above the fit's, and
/// the intensity rows at them.
pub(crate) struct HistoryNodes {
    nodes: CohortNodes,
    pub(crate) rows: IntensityRows,
}

impl HistoryNodes {
    pub(crate) fn new(
        model: &EventHistoryPredictor,
        covariates: ArrayView2<'_, f64>,
        history: &SubjectHistory,
        refinement: usize,
    ) -> Result<Self, EventHistoryError> {
        if covariates.ncols() != model.covariate_names().len() {
            return Err(EventHistoryError::InvalidInput {
                reason: format!(
                    "the history's covariate rows have {} columns, the model's schema {}",
                    covariates.ncols(),
                    model.covariate_names().len()
                ),
            });
        }
        let mut one = EventHistoryCohort {
            mark_names: model.mark_names().to_vec(),
            mark_kinds: model.mark_kinds().to_vec(),
            covariate_names: model.covariate_names().to_vec(),
            covariate_levels: model.covariate_levels().to_vec(),
            covariates: covariates.to_owned(),
            subjects: vec![history.clone()],
        };
        one.validate()?;
        let nodes = expand_nodes(&one, model.document.quadrature_order, model.document.mesh_refinement + refinement)?;
        let rows = IntensityRows::new(model, nodes.node_data.view())?;
        Ok(Self { nodes, rows })
    }

    pub(crate) fn subject(&self) -> &SubjectNodes {
        &self.nodes.subjects[0]
    }
}

/// The history a window opens after: its covariate rows, which its segments
/// index, and the marks whose compensators it carries.
pub(crate) struct Opening<'a> {
    pub covariates: ArrayView2<'a, f64>,
    pub history: SubjectHistory,
    pub compensated: Vec<bool>,
}

/// One forecast window, before it is laid out on a mesh.
pub(crate) struct WindowSpec<'a> {
    pub stratum: usize,
    /// The history whose filtered state the window continues from, or `None`
    /// for the stationary prior.
    pub opening: Option<Opening<'a>>,
    /// The covariate path over the window, from its start to its last horizon,
    /// as segments of `table`.
    pub path: SubjectHistory,
    pub table: Array2<f64>,
    pub horizons: &'a [f64],
    /// The marks the subject is still at risk for.
    pub at_risk: Vec<bool>,
}

/// One killed run of a window: the marks whose hazards kill it and the marks
/// whose expected counts it reports. A window has a base run, killed by the
/// terminal marks and reporting them and the recurrent marks, and one run for
/// each once-only mark still at risk, killed by that mark's own hazard as well.
struct KilledRun {
    exposed: Vec<bool>,
    reported: Vec<bool>,
}

/// One application of the cell rule: a cell of the mesh, or the part of one up
/// to a horizon inside it.
struct Step {
    /// The rows of its outer nodes, then of every outer node's own chain: the
    /// rule from the cell's start to that node, and the node.
    first_row: usize,
    /// Whether it is a whole cell, which the later ones continue from.
    advances: bool,
    /// Whether it ends at a horizon.
    reports: bool,
}

/// A forecast window laid out on one mesh.
pub(crate) struct Window<'a> {
    model: &'a EventHistoryPredictor,
    stratum: usize,
    opening: Option<(HistoryNodes, &'a [bool])>,
    runs: Vec<KilledRun>,
    steps: Vec<Step>,
    rows: IntensityRows,
    /// Per row, its weight in its own chain's rule.
    weights: Vec<f64>,
    horizons: usize,
}

/// A filtered latent state: the grid and log density at a time, with the
/// density's split for the kernel out of it.
struct LatentState {
    grid: Arc<Grid<f64>>,
    log_alpha: Vec<f64>,
    density: SplitDensity<f64>,
    time: f64,
}

impl LatentState {
    /// The state a filter pass ends in, at `time`.
    fn after(mut pass: ForwardPass<f64>, time: f64) -> Self {
        Self {
            grid: pass.grids.pop().expect("a chain has nodes"),
            log_alpha: pass.log_alpha.pop().expect("a chain has nodes"),
            density: pass.densities.pop().expect("a chain has nodes"),
            time,
        }
    }
}

/// Where a killed run stands at a time.
#[derive(Clone)]
struct Position {
    state: Option<Arc<LatentState>>,
    log_survival: f64,
    counts: Vec<f64>,
}

impl WindowSpec<'_> {
    /// The covariate path with a segment also begun at every reference-grid
    /// time inside it. A risk-set normaliser is linear between those times, so
    /// the intensities have a kink at each one, and no cell may cross it.
    pub(crate) fn path_with_kinks(&self, model: &EventHistoryPredictor) -> SubjectHistory {
        let mut path = self.path.clone();
        if let Some(snapshot) = &model.fitted.centring {
            path.segments.extend(
                snapshot
                    .grid
                    .times
                    .iter()
                    .filter(|t| **t > self.path.entry && **t < self.path.exit)
                    .map(|&start| CovariateSegment { start, row: self.path.covariate_row_at(start, false) }),
            );
            path.segments.sort_by(|a, b| a.start.total_cmp(&b.start));
        }
        path
    }

    /// Lay the window out with every interval between breakpoints split into
    /// `2^refinement` cells, and its history as many mesh rungs above the
    /// fit's.
    pub(crate) fn on_mesh<'a>(
        &'a self,
        model: &'a EventHistoryPredictor,
        refinement: usize,
    ) -> Result<Window<'a>, EventHistoryError> {
        // The reference population's law must cover everything the window reads.
        let opens = self.opening.as_ref().map_or(self.path.entry, |opening| opening.history.entry);
        for t in [opens, self.path.exit] {
            model.fitted.risk_set_normaliser_at(self.stratum, t)?;
        }
        let path = self.path_with_kinks(model);
        let order = model.document.quadrature_order;
        let rows_per_step = order * (order + 2);
        let steps = mesh_cells(&path, false, 0).len() as f64 * (refinement as f64).exp2() + self.horizons.len() as f64;
        within_budget(
            steps * (rows_per_step * (model.coefficients().len() + self.table.ncols() + 1)) as f64,
            &format!("a forecast window whose intervals are split into 2^{refinement} cells"),
        )?;
        let (gl_nodes, gl_weights) = gam_math::special::gauss_legendre(order);
        let mut steps = Vec::new();
        let mut nodes: Vec<(f64, f64)> = Vec::new();
        let mut lay = |left: f64, right: f64, advances: bool, reports: bool| {
            steps.push(Step { first_row: nodes.len(), advances, reports });
            let outer: Vec<(f64, f64)> = cell_rule(left, right, &gl_nodes, &gl_weights).collect();
            nodes.extend(&outer);
            for (t, _) in outer {
                nodes.extend(cell_rule(left, t, &gl_nodes, &gl_weights));
                nodes.push((t, 0.0));
            }
        };
        for (left, right) in mesh_cells(&path, false, refinement) {
            for &horizon in self.horizons.iter().filter(|h| **h > left && **h < right) {
                lay(left, horizon, false, true);
            }
            lay(left, right, true, self.horizons.contains(&right));
        }
        let covariates = self.table.ncols();
        let mut rows = Array2::<f64>::zeros((nodes.len(), covariates + 1));
        for (mut row, &(t, _)) in rows.rows_mut().into_iter().zip(&nodes) {
            row.slice_mut(s![..covariates]).assign(&self.table.row(path.covariate_row_at(t, false)));
            row[covariates] = t;
        }
        let kinds = model.mark_kinds();
        let marks = kinds.len();
        let killed_by = |also: Option<usize>| -> Vec<bool> {
            (0..marks).map(|k| self.at_risk[k] && (kinds[k] == MarkKind::Terminal || also == Some(k))).collect()
        };
        let mut runs = vec![KilledRun {
            exposed: killed_by(None),
            reported: (0..marks).map(|d| self.at_risk[d] && kinds[d] != MarkKind::Once).collect(),
        }];
        for once in (0..marks).filter(|&d| kinds[d] == MarkKind::Once && self.at_risk[d]) {
            runs.push(KilledRun {
                exposed: killed_by(Some(once)),
                reported: (0..marks).map(|d| d == once).collect(),
            });
        }
        let opening = match &self.opening {
            Some(opening) => Some((
                HistoryNodes::new(model, opening.covariates, &opening.history, refinement)?,
                opening.compensated.as_slice(),
            )),
            None => None,
        };
        Ok(Window {
            model,
            stratum: self.stratum,
            opening,
            runs,
            steps,
            rows: IntensityRows::new(model, rows.view())?,
            weights: nodes.into_iter().map(|(_, weight)| weight).collect(),
            horizons: self.horizons.len(),
        })
    }
}

impl Window<'_> {
    /// The survival and every mark's expected count, `horizons × (1 + marks)`,
    /// at one parameter state under Gauss-Hermite rule `gh`.
    pub(crate) fn evaluate(&self, state: &ParameterState, gh: &GaussHermite) -> Result<Array2<f64>, EventHistoryError> {
        let marks = self.model.mark_kinds().len();
        // A filter keeps three densities per node of its longest chain.
        let chain = self.model.document.quadrature_order + 1;
        let longest = self.opening.as_ref().map_or(chain, |(history, _)| history.subject().len().max(chain));
        within_budget(
            3.0 * longest as f64 * product_grid_size(gh.order, state.rates.len())? as f64,
            &format!("a forecast's filter chain of {longest} nodes at Gauss-Hermite order {} over {} atoms", gh.order, state.rates.len()),
        )?;
        let intensities = self.rows.at(state, self.stratum)?;
        let opened = match &self.opening {
            Some((history, compensated)) => {
                let at_history = history.rows.at(state, self.stratum)?;
                let nodes = history.subject();
                let pass = forward_filter(&at_history.inputs(self.model, state, gh, nodes), None, compensated)?;
                Some(Arc::new(LatentState::after(pass, nodes.times[nodes.len() - 1])))
            }
            None => None,
        };
        let opening = Position { state: opened, log_survival: 0.0, counts: vec![0.0; marks] };
        let mut positions = vec![opening; self.runs.len()];
        let mut table = Array2::<f64>::zeros((self.horizons, 1 + marks));
        let mut reported = 0;
        for step in &self.steps {
            let reached = self
                .runs
                .iter()
                .zip(&positions)
                .map(|(run, from)| self.across(step, run, from, state, &intensities, gh))
                .collect::<Result<Vec<Position>, EventHistoryError>>()?;
            if step.reports {
                table[[reported, 0]] = reached[0].log_survival.exp();
                for (run, position) in self.runs.iter().zip(&reached) {
                    for d in (0..marks).filter(|&d| run.reported[d]) {
                        table[[reported, 1 + d]] = position.counts[d];
                    }
                }
                reported += 1;
            }
            if step.advances {
                positions = reached;
            }
        }
        Ok(table)
    }

    /// One run carried from `from` across one step. The survival at every outer
    /// node is its own filter chain from the step's start, and every mark's
    /// sub-density `S(t) E[λ_d(t) | alive]` is summed on the outer rule.
    fn across(
        &self,
        step: &Step,
        run: &KilledRun,
        from: &Position,
        state: &ParameterState,
        intensities: &Intensities,
        gh: &GaussHermite,
    ) -> Result<Position, EventHistoryError> {
        let marks = run.exposed.len();
        let order = self.model.document.quadrature_order;
        let filter = |first_row: usize, count: usize| -> Result<ForwardPass<f64>, EventHistoryError> {
            let rows = first_row..first_row + count;
            let times = self.rows.times[rows.clone()].to_vec();
            let weights = self.weights[rows].to_vec();
            let nodes = SubjectNodes {
                first_row,
                gaps: times.windows(2).map(|w| w[1] - w[0]).collect(),
                exposures: Array2::from_shape_fn((count, marks), |(n, d)| if run.exposed[d] { weights[n] } else { 0.0 }),
                counts: Array2::zeros((count, marks)),
                covariate_rows: vec![0; count],
                times,
                weights,
            };
            let mut inputs = intensities.inputs(self.model, state, gh, &nodes);
            let from = from.state.as_deref();
            inputs.continuation_gap = from.map_or(0.0, |s| nodes.times[0] - s.time);
            forward_filter(&inputs, from.map(|s| (&*s.grid, s.log_alpha.as_slice(), &s.density)), &run.exposed)
        };
        // Every sum starts from no mass, which is all an idle mark has.
        let mut log_sub_densities = vec![vec![f64::NEG_INFINITY]; marks];
        for j in 0..order {
            let first_row = step.first_row + order + j * (order + 1);
            let pass = filter(first_row, order + 1)?;
            let log_survival: f64 = pass.log_normalisers.iter().sum();
            let row = (first_row + order) * marks..(first_row + order + 1) * marks;
            let expected = expected_intensities(
                &pass.grids[order],
                &pass.log_predicted[order],
                &intensities.eta0[row.clone()],
                &state.loadings,
                intensities.log_normaliser.as_ref().map(|values| &values[row]),
                marks,
                state.rates.len(),
            );
            for d in (0..marks).filter(|&d| run.reported[d] || run.exposed[d]) {
                log_sub_densities[d].push((self.weights[step.first_row + j] * expected[d]).ln() + log_survival);
            }
        }
        let pass = filter(step.first_row, order)?;
        let log_sub_densities: Vec<f64> = log_sub_densities.iter().map(|terms| log_sum_exp(terms)).collect();
        let (log_decrement, increments) = coupled(run, pass.log_normalisers.iter().sum(), &log_sub_densities);
        let survival = from.log_survival.exp();
        let mut counts = from.counts.clone();
        if survival > 0.0 {
            for (count, increment) in counts.iter_mut().zip(&increments) {
                *count += survival * increment;
            }
        }
        Ok(Position {
            state: Some(Arc::new(LatentState::after(pass, self.rows.times[step.first_row + order - 1]))),
            log_survival: from.log_survival + log_decrement,
            counts,
        })
    }
}

/// Refuse to hold `values` numbers where they do not fit this machine's
/// materialisation budget.
fn within_budget(values: f64, what: &str) -> Result<(), EventHistoryError> {
    let bytes = values * std::mem::size_of::<f64>() as f64;
    let budget = gam_runtime::resource::ResourcePolicy::default_library().max_single_materialization_bytes as f64;
    if bytes > budget {
        return Err(EventHistoryError::NumericalFailure {
            reason: format!(
                "{what} needs about {:.1} GiB, above this machine's {:.1} GiB materialisation budget",
                bytes / f64::from(1u32 << 30),
                budget / f64::from(1u32 << 30)
            ),
        });
    }
    Ok(())
}

/// A run's step as one evolution of survival and incidence: the log survival
/// decrement and every reported mark's increment, relative to the survival at
/// the step's start, from the log of every mark's sub-density sum.
///
/// The marks that kill the run share the survival decrement `−expm1(L)` in
/// proportion to their sub-density sums, so a constant hazard is exact on any
/// mesh. The shares are formed from logarithms: a hazard that kills everyone
/// early in the step leaves sub-densities far below the smallest number, in
/// the same proportions. A reported mark that does not kill the run keeps its
/// sub-density sum. A run that nothing kills keeps its survival exactly,
/// whatever roundoff its filter's normalisers carry.
fn coupled(run: &KilledRun, log_decrement: f64, log_sub_densities: &[f64]) -> (f64, Vec<f64>) {
    let killing: Vec<f64> =
        log_sub_densities.iter().zip(&run.exposed).map(|(density, exposed)| if *exposed { *density } else { f64::NEG_INFINITY }).collect();
    let killed = log_sum_exp(&killing);
    let increments = (0..run.reported.len())
        .map(|d| match (run.reported[d], run.exposed[d]) {
            (false, _) => 0.0,
            (true, false) => log_sub_densities[d].exp(),
            (true, true) if killed == f64::NEG_INFINITY => 0.0,
            (true, true) => -log_decrement.exp_m1() * (log_sub_densities[d] - killed).exp(),
        })
        .collect();
    (if run.exposed.contains(&true) { log_decrement } else { 0.0 }, increments)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terminal_and_recurrent() -> KilledRun {
        KilledRun {
            exposed: vec![true, false],
            reported: vec![true, true],
        }
    }

    #[test]
    fn a_step_whose_killing_hazard_is_zero_adds_nothing() {
        // A terminal log rate near −800: its hazard is zero in arithmetic, and
        // the survival did not move.
        let (log_decrement, increments) = coupled(&terminal_and_recurrent(), 0.0, &[f64::NEG_INFINITY, 0.3_f64.ln()]);
        assert_eq!((log_decrement, increments[0]), (0.0, 0.0));
        assert!((increments[1] - 0.3).abs() < 1e-15);
    }

    #[test]
    fn a_step_nobody_survives_still_shares_its_deaths() {
        // Hazards so high that every sub-density at the step's nodes is below
        // the smallest number: the marks still share all the deaths.
        let run = KilledRun { exposed: vec![true, true], reported: vec![true, true] };
        let (_, increments) = coupled(&run, -2.0e4, &[-900.0, -900.0 + 3.0_f64.ln()]);
        assert!((increments[0] - 0.25).abs() < 1e-12 && (increments[1] - 0.75).abs() < 1e-12, "{increments:?}");
    }

    #[test]
    fn killing_marks_share_the_survival_decrement() {
        let run = KilledRun {
            exposed: vec![true, true, false],
            reported: vec![true, true, true],
        };
        let (log_decrement, increments) = coupled(&run, -3.0, &[0.61_f64.ln(), 0.29_f64.ln(), 1.7_f64.ln()]);
        // Each route is a handful of operations on numbers of at most three.
        let bar = 32.0 * f64::EPSILON;
        let sum = log_decrement.exp() + increments[0] + increments[1];
        assert!((sum - 1.0).abs() <= bar, "survival and incidences sum to {sum}");
        let ratio = increments[0] / increments[1];
        assert!((ratio - 0.61 / 0.29).abs() <= bar, "share ratio {ratio} vs {}", 0.61 / 0.29);
        assert!((increments[2] - 1.7).abs() <= bar);
    }
}
