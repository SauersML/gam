//! Jeffreys' prior on what no penalty reaches.
//!
//! The likelihood of a mark nobody had only rises as the mark's log-intensity
//! falls, and so does that of a covariate level without an event. There is no
//! finite fit then, and no smoothing penalty reaches the coefficient. Jeffreys'
//! prior bounds it. Where the data say little it counts half an event, and it fades
//! as events come in: over an exposure `E`, a mark is fitted at `0.47/E` without an
//! event, at `1.42/E` with one, and at `20.02/E` with twenty.
//!
//! It is part of every fit, on the directions of a mark's block that no penalty
//! reaches ([`EventHistoryFamily::with_prior`]). The model's form decides which these
//! are and not who had an event, so two cohorts that differ by one event are fitted
//! under one prior. A penalised direction has its smoothing prior, the loadings have the
//! prior that decides the number of factors, and neither may be counted again here.
//!
//! The information it is read from is the marks' at the population intensity,
//! `Σ_n Δ_dn e^{η_dn} x_dn x_dnᵀ` in the block of mark `d`. It does not depend
//! on the loadings, and each of its derivatives has the same form with one more
//! factor per node.

use super::EventHistoryFamily;
use crate::cohort::{CohortNodes, EventHistoryError, SubjectNodes};
use faer::Side;
use gam_custom_family::unpenalized_directions;
use gam_linalg::faer_ndarray::{FaerEigh, fast_xt_diag_x};
use gam_problem::custom_family::Information;
use gam_problem::{ParameterBlockSpec, ParameterBlockState};
use ndarray::{Array1, Array2, ArrayView2, Axis, Zip, s};
use std::ops::Range;
use std::sync::Arc;

impl EventHistoryFamily {
    /// Record the directions Jeffreys' prior acts on: those that no penalty of a mark's
    /// block reaches, in units in which the information along them counts events
    /// ([`unpenalized_directions`]). The latent and the noise block and the blocks of
    /// measured marks stay out: the information says nothing about them.
    pub(super) fn with_prior(mut self, specs: &[ParameterBlockSpec]) -> Result<Self, String> {
        let offsets = self.block_offsets();
        let measured: Vec<usize> = self.measured_marks().collect();
        let mut columns: Vec<Array1<f64>> = Vec::new();
        for d in (0..self.marks()).filter(|d| !measured.contains(d)) {
            for direction in unpenalized_directions(&specs[d..=d])?.columns() {
                let mut column = Array1::zeros(self.total_width());
                column.slice_mut(s![offsets[d]..offsets[d + 1]]).assign(&direction);
                columns.push(column);
            }
        }
        let span = Array2::from_shape_fn((self.total_width(), columns.len()), |(row, column)| columns[column][row]);
        self.prior_span = (!columns.is_empty()).then(|| Arc::new(span));
        Ok(self)
    }

    /// Refuse a formula with a direction that no penalty reaches and that moves its mark only
    /// where nothing is fitted: before people enter, or for an event once they are not at risk
    /// and for a measurement where it is not read. The time before entry is given, so nothing says
    /// what the coefficient is. The audit of the design sees all of its rows and lets it pass.
    pub(super) fn check_followed(&self, specs: &[ParameterBlockSpec]) -> Result<(), EventHistoryError> {
        if self.nodes.subjects.iter().all(|subject| subject.known.is_none()) {
            return Ok(());
        }
        let failed = |reason: String| EventHistoryError::NumericalFailure { reason };
        let measured: Vec<usize> = self.measured_marks().collect();
        for (d, spec) in specs[..self.marks()].iter().enumerate() {
            let directions = unpenalized_directions(&specs[d..=d]).map_err(failed)?;
            if directions.is_empty() {
                continue;
            }
            let is_measured = measured.contains(&d);
            let fitted = self.at_nodes(|subject| {
                if is_measured {
                    let read = |readings: &Vec<(usize, f64)>| f64::from(readings.iter().any(|&(mark, _)| mark == d));
                    subject.readings.iter().map(read).collect()
                } else {
                    subject.followed_exposures(d)
                }
            });
            let mut moved = self.designs[d].dot(&directions);
            for (mut row, &fitted) in moved.rows_mut().into_iter().zip(&fitted) {
                if fitted == 0.0 {
                    row.fill(0.0);
                }
            }
            let (values, _) = moved.t().dot(&moved).eigh(Side::Lower).map_err(|error| failed(error.to_string()))?;
            let largest = values.iter().copied().fold(0.0, f64::max);
            let name = &spec.name;
            if !is_measured && fitted.iter().all(|&fitted| fitted == 0.0) {
                return Err(EventHistoryError::InvalidData {
                    reason: format!("mark {name:?}: nobody is at risk of it after entry, so its rate cannot be fitted"),
                });
            }
            // The rule by which the design's own rank is read.
            if values.iter().any(|&value| value <= 100.0 * values.len() as f64 * f64::EPSILON * largest) {
                let (when, others) = if is_measured {
                    ("where it is read", " or only where nobody is read")
                } else {
                    ("while people are followed and at risk", ", or if everybody with one of its values had the event before")
                };
                return Err(EventHistoryError::InvalidInput {
                    reason: format!(
                        "mark {name:?}: nothing {when} tells the unpenalized terms of its formula apart, so their coefficients cannot be fitted; that happens if a covariate differs only before entry{others}: remove its term or give it a penalty"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Refuse states that are not this family's, or not those of `blocks` specs.
    pub(super) fn check_blocks(&self, states: &[ParameterBlockState], blocks: usize) -> Result<(), String> {
        if blocks != states.len() {
            return Err(format!("event history: {blocks} specs for {} block states", states.len()));
        }
        self.validate_states(states)
    }

    /// A number per node, in the order of the designs' rows.
    fn at_nodes(&self, of: impl Fn(&SubjectNodes) -> Vec<f64>) -> Array1<f64> {
        self.nodes.subjects.iter().flat_map(of).collect()
    }

    /// Hand every mark `d` to `visit` with its block, its design and
    /// `Δ_dn e^{η_dn} f_dn` at the nodes, with `f_dn` the product over
    /// `directions` of the predictor's move along each, times `x_dnᵀ W x_dn`
    /// where a weight `W` is given. A mark where that is zero throughout is
    /// left out.
    fn each_mark(
        &self,
        states: &[ParameterBlockState],
        blocks: usize,
        weight: Option<&Array2<f64>>,
        directions: &[&Array1<f64>],
        mut visit: impl FnMut(Range<usize>, &Array2<f64>, Array1<f64>),
    ) -> Result<(), String> {
        self.check_blocks(states, blocks)?;
        let offsets = self.block_offsets();
        for (d, design) in self.designs.iter().enumerate() {
            let block = offsets[d]..offsets[d + 1];
            let mut factor = match weight {
                Some(weight) => {
                    let weighted = design.dot(&weight.slice(s![block.clone(), block.clone()]));
                    (&weighted * &**design).sum_axis(Axis(1))
                }
                None => Array1::ones(design.nrows()),
            };
            for direction in directions {
                factor *= &design.dot(&direction.slice(s![block.clone()]));
            }
            if factor.iter().all(|f| *f == 0.0) {
                continue;
            }
            Zip::from(&mut factor)
                .and(&self.at_nodes(|subject| subject.followed_exposures(d)))
                .and(&states[d].eta)
                .for_each(|f, exposure, eta| *f *= exposure * eta.exp());
            visit(block, design, factor);
        }
        Ok(())
    }

    /// `Σ_n Δ_dn e^{η_dn} f_dn x_dn x_dnᵀ` in the block of every mark `d`, with
    /// `f_dn` as in [`Self::each_mark`]: the information, its derivatives along
    /// the directions, and their contractions with `W`.
    pub(super) fn mark_information(
        &self,
        states: &[ParameterBlockState],
        blocks: usize,
        weight: Option<&Array2<f64>>,
        directions: &[&Array1<f64>],
    ) -> Result<Array2<f64>, String> {
        let mut information = Array2::zeros((self.total_width(), self.total_width()));
        self.each_mark(states, blocks, weight, directions, |block, design, factor| {
            information.slice_mut(s![block.clone(), block]).assign(&fast_xt_diag_x(design, &factor));
        })?;
        Ok(information)
    }

    /// The third derivative of the marks' log-likelihood along coefficient `j` of every mark's
    /// block at once: at the population intensity for the people of whom nothing was known at
    /// entry, and exact for the others. What was known has told a person's own level already, so
    /// their follow-up says much less of the population's than its events would on their own.
    pub(crate) fn rate_skew(&self, states: &[ParameterBlockState], j: usize) -> Result<Array2<f64>, String> {
        let offsets = self.block_offsets();
        let blocks = || offsets[..=self.marks()].windows(2).map(|block| block[0]..block[1]).filter(|block| j < block.len());
        let mut along = Array1::zeros(self.total_width());
        blocks().for_each(|block| along[block.start + j] = 1.0);
        let (known, unknown) = self.by_known_history();
        let mut skew = -unknown.mark_information(states, states.len(), None, &[&along])?;
        if let Some(known) = known {
            for block in blocks() {
                along.fill(0.0);
                along[block.start + j] = 1.0;
                let own = s![block.clone(), block];
                let turned = known.directional_hessian(states, &along)?;
                skew.slice_mut(own).scaled_add(-1.0, &turned.slice(own));
            }
        }
        Ok(skew)
    }

    /// The family of the people of whom something was known at entry, where there are any, and
    /// this family without their exposure.
    fn by_known_history(&self) -> (Option<Self>, Self) {
        let with = |subjects: Vec<SubjectNodes>| {
            let nodes = CohortNodes { subjects, ..(*self.nodes).clone() };
            Self { nodes: Arc::new(nodes), ..self.clone() }
        };
        let known: Vec<_> = self.nodes.subjects.iter().filter(|subject| subject.known.is_some()).cloned().collect();
        if known.is_empty() {
            return (None, self.clone());
        }
        let mut others = self.nodes.subjects.clone();
        for subject in others.iter_mut().filter(|subject| subject.known.is_some()) {
            subject.exposures.fill(0.0);
        }
        (Some(with(known)), with(others))
    }
}

/// The marks' information at one set of block states.
pub(crate) struct MarkInformation {
    pub(crate) family: EventHistoryFamily,
    pub(crate) states: Vec<ParameterBlockState>,
    pub(crate) blocks: usize,
}

impl Information for MarkInformation {
    fn matrix(&self, along: &[&Array1<f64>]) -> Result<Array2<f64>, String> {
        self.family.mark_information(&self.states, self.blocks, None, along)
    }

    fn along_each_within(
        &self,
        along: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let mut rows = Array2::zeros((self.family.total_width(), basis.ncols().pow(2)));
        self.family.each_mark(&self.states, self.blocks, None, along, |block, design, factor| {
            let within = design.dot(&basis.slice(s![block.clone(), ..]));
            for (a, column) in block.zip(design.columns()) {
                let moved = fast_xt_diag_x(&within, &(&factor * &column));
                for (entry, value) in rows.row_mut(a).iter_mut().zip(moved.iter()) {
                    *entry = *value;
                }
            }
        })?;
        Ok(rows)
    }

    fn trace_gradient(&self, weight: &Array2<f64>) -> Result<Option<Array1<f64>>, String> {
        let mut gradient = Array1::zeros(self.family.total_width());
        self.family.each_mark(&self.states, self.blocks, Some(weight), &[], |block, design, factor| {
            gradient.slice_mut(s![block]).assign(&design.t().dot(&factor));
        })?;
        Ok(Some(gradient))
    }

    fn trace_curvature(
        &self,
        weight: &Array2<f64>,
        along: &[&Array1<f64>],
    ) -> Result<Option<Array2<f64>>, String> {
        self.family.mark_information(&self.states, self.blocks, Some(weight), along).map(Some)
    }

    fn along_each_against(
        &self,
        _: &[Array1<f64>],
        _: &dyn Fn() -> Vec<Array2<f64>>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        Ok(None)
    }

    fn traced_along_each(
        &self,
        _: ArrayView2<'_, f64>,
        _: &Array2<f64>,
        _: &Array2<f64>,
    ) -> Result<Option<(Array1<f64>, Array2<f64>)>, String> {
        Ok(None)
    }
}
