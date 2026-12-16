//! Jeffreys' prior on what no event bounds.
//!
//! The likelihood of a mark nobody had only rises as the mark's log-intensity
//! falls, and so does that of a covariate level without an event. There is no
//! finite fit then, and no smoothing penalty reaches the coefficient. Jeffreys'
//! prior bounds it: it counts half an event for the coefficient, so a mark with
//! no event is fitted at `1/(2E)` for an exposure `E`.
//!
//! The prior is armed only where the fit without it proves that it has no
//! finite mode ([`JeffreysArming`]); every other fit is the penalised
//! likelihood's own. It acts on the directions of the mark blocks that no
//! penalty reaches. A penalised direction has its smoothing prior, the loadings
//! have the prior that decides the number of factors, and neither may be
//! counted again here.
//!
//! The information it is read from is the marks' at the population intensity,
//! `Σ_n Δ_dn e^{η_dn} x_dn x_dnᵀ` in the block of mark `d`. It does not depend
//! on the loadings, and each of its derivatives has the same form with one more
//! factor per node.

use super::EventHistoryFamily;
use gam_custom_family::JeffreysArming;
use gam_linalg::faer_ndarray::fast_xt_diag_x;
use gam_problem::custom_family::{JeffreysCompletionOuterDerivatives, JeffreysThirdInformationDerivative};
use gam_problem::jeffreys_arming::JeffreysArmingEvidence;
use gam_problem::{ParameterBlockSpec, ParameterBlockState};
use ndarray::{Array1, Array2, Axis, Zip, s};

/// The sum of the blocks' penalties, each at unit size, whose kernel is what no
/// penalty of a block of log-rates reaches. Every other block is held out of the
/// kernel whole.
pub(super) fn aggregate_penalty(specs: &[ParameterBlockSpec], log_rates: impl Fn(usize) -> bool) -> Array2<f64> {
    let width: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
    let mut aggregate = Array2::eye(width);
    let mut end = 0;
    for (block, spec) in specs.iter().enumerate() {
        let start = end;
        end += spec.design.ncols();
        if !log_rates(block) {
            continue;
        }
        let mut block = aggregate.slice_mut(s![start..end, start..end]);
        block.fill(0.0);
        for penalty in &spec.penalties {
            let penalty = penalty.to_dense();
            let size = penalty.iter().map(|x| x * x).sum::<f64>().sqrt();
            if size > 0.0 {
                block.scaled_add(1.0 / size, &penalty);
            }
        }
    }
    aggregate
}

impl EventHistoryFamily {
    pub(super) fn check_blocks(&self, states: &[ParameterBlockState], specs: &[ParameterBlockSpec]) -> Result<(), String> {
        if specs.len() != states.len() {
            return Err(format!("event history: {} specs for {} block states", specs.len(), states.len()));
        }
        self.validate_states(states)
    }

    /// `Σ_n Δ_dn e^{η_dn} f_dn x_dn x_dnᵀ` in the block of every mark `d`, with
    /// `f_dn` the product over `directions` of the predictor's move along each,
    /// times `x_dnᵀ W x_dn` where a weight `W` is given: the information, its
    /// derivatives along the directions, and their contractions with `W`.
    pub(super) fn mark_information(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: Option<&Array2<f64>>,
        directions: &[&Array1<f64>],
    ) -> Result<Array2<f64>, String> {
        self.check_blocks(states, specs)?;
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
                .and(self.nodes.exposures.column(d))
                .and(&states[d].eta)
                .for_each(|f, exposure, eta| *f *= exposure * eta.exp());
            information.slice_mut(s![block.clone(), block]).assign(&fast_xt_diag_x(&**design, &factor));
        }
        Ok(information)
    }
}

impl JeffreysArming for EventHistoryFamily {
    fn with_jeffreys_armed(&self, evidence: Option<&JeffreysArmingEvidence>) -> Self {
        Self { jeffreys_armed: evidence.is_some(), ..self.clone() }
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
                self.mark_information(block_states, specs, None, &[d_beta_u_flat, d_beta_v_flat, &along])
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
        self.mark_information(block_states, specs, Some(weight), &[d_beta_u_flat]).map(Some)
    }

    fn contracted_trace_hessian_second_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
        d_beta_w_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.mark_information(block_states, specs, Some(weight), &[d_beta_u_flat, d_beta_w_flat]).map(Some)
    }
}
