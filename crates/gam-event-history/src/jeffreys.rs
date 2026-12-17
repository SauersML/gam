//! Jeffreys' prior on what no penalty reaches.
//!
//! The likelihood of a mark nobody had only rises as the mark's log-intensity
//! falls, and so does that of a covariate level without an event. There is no
//! finite fit then, and no smoothing penalty reaches the coefficient. Jeffreys'
//! prior bounds it: it counts half an event for the coefficient, so a mark with
//! `y` events over an exposure `E` is fitted at `(y + 1/2)/E`.
//!
//! The prior is part of every fit's objective, whether or not a mark had events.
//! Its pull stays half an event while the information grows with the events, so it
//! fades by itself, and two cohorts that differ by one event have fits that differ by
//! about one event. It acts on the directions of a mark's block that no penalty
//! reaches ([`EventHistoryFamily::with_penalties`]), which the model's form decides and not
//! its data. A penalised direction has its smoothing prior, the loadings have the
//! prior that decides the number of factors, and neither may be counted again here.
//!
//! The information it is read from is the marks' at the population intensity,
//! `Σ_n Δ_dn e^{η_dn} x_dn x_dnᵀ` in the block of mark `d`. It does not depend
//! on the loadings, and each of its derivatives has the same form with one more
//! factor per node.

use super::EventHistoryFamily;
use crate::cohort::SubjectNodes;
use gam_linalg::faer_ndarray::fast_xt_diag_x;
use gam_problem::custom_family::{JeffreysCompletionOuterDerivatives, JeffreysThirdInformationDerivative};
use gam_problem::{ParameterBlockSpec, ParameterBlockState};
use ndarray::{Array1, Array2, Axis, Zip, s};
use std::sync::Arc;

impl EventHistoryFamily {
    /// Record what the penalties reach: a matrix whose kernel is what no penalty of a
    /// mark's block does. Every other block, and that of a measured mark, is held out
    /// of the kernel whole.
    pub(super) fn with_penalties(mut self, specs: &[ParameterBlockSpec]) -> Self {
        let offsets = self.block_offsets();
        let mut penalised = Array2::eye(self.total_width());
        let measured: Vec<usize> = self.measured_marks().collect();
        for (d, spec) in specs[..self.marks()].iter().enumerate() {
            if measured.contains(&d) {
                continue;
            }
            let block = offsets[d]..offsets[d + 1];
            let mut sum = Array2::zeros((block.len(), block.len()));
            for part in spec.penalties.iter().map(|penalty| penalty.to_dense()) {
                let size = part.iter().map(|x| x * x).sum::<f64>().sqrt();
                if size > 0.0 {
                    sum.scaled_add(1.0 / size, &part);
                }
            }
            penalised.slice_mut(s![block.clone(), block]).assign(&sum);
        }
        self.penalised = Some(Arc::new(penalised));
        self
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

    /// `Σ_n Δ_dn e^{η_dn} f_dn x_dn x_dnᵀ` in the block of every mark `d`, with
    /// `f_dn` the product over `directions` of the predictor's move along each,
    /// times `x_dnᵀ W x_dn` where a weight `W` is given: the information, its
    /// derivatives along the directions, and their contractions with `W`.
    pub(super) fn mark_information(
        &self,
        states: &[ParameterBlockState],
        blocks: usize,
        weight: Option<&Array2<f64>>,
        directions: &[&Array1<f64>],
    ) -> Result<Array2<f64>, String> {
        self.check_blocks(states, blocks)?;
        let offsets = self.block_offsets();
        let mut information = Array2::zeros((self.total_width(), self.total_width()));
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
                .and(&self.at_nodes(|subject| subject.exposures.column(d).to_vec()))
                .and(&states[d].eta)
                .for_each(|f, exposure, eta| *f *= exposure * eta.exp());
            information.slice_mut(s![block.clone(), block]).assign(&fast_xt_diag_x(&**design, &factor));
        }
        Ok(information)
    }

    /// The third derivative of the marks' log-likelihood at the population intensity
    /// along coefficient `j` of every mark's block at once.
    pub(crate) fn rate_skew(&self, states: &[ParameterBlockState], j: usize) -> Result<Array2<f64>, String> {
        let mut along = Array1::zeros(self.total_width());
        for block in self.block_offsets()[..=self.marks()].windows(2).filter(|block| block[0] + j < block[1]) {
            along[block[0] + j] = 1.0;
        }
        Ok(-self.mark_information(states, states.len(), None, &[&along])?)
    }
}

impl JeffreysThirdInformationDerivative for EventHistoryFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let width = self.total_width();
        (0..width)
            .map(|axis| {
                let along = Array1::from_shape_fn(width, |i| f64::from(i == axis));
                self.mark_information(block_states, specs.len(), None, &[d_beta_u_flat, d_beta_v_flat, &along])
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }
}

impl JeffreysCompletionOuterDerivatives for EventHistoryFamily {
    fn contracted_trace_hessian_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.mark_information(block_states, specs.len(), Some(weight), &[d_beta_u_flat]).map(Some)
    }

    fn contracted_trace_hessian_second_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
        d_beta_w_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.mark_information(block_states, specs.len(), Some(weight), &[d_beta_u_flat, d_beta_w_flat]).map(Some)
    }
}
