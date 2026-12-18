//! The survival location-scale row as a [`ChannelRow`]: what a ψ that moves the
//! location or the log-σ design adds to the joint criterion comes from
//! [`design_motion`], out of the row programs that give the Hessian.

use super::wiggle_row::{ENTRY_ORDERS, EXIT_ORDERS};
use super::*;
use crate::custom_family::CustomFamilyHyperLayout;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{ChannelRow, Channels};
use crate::gamlss::design_motion;
use crate::gamlss::likelihood_rows::{ChannelDesign, ChannelRowFamily, LikelihoodRows};
use gam_runtime::resource::ResourcePolicy;

/// The exit and the entry channel of the location and of log σ.
const EXIT_ENTRY: [(usize, usize); 2] = [(3, 4), (6, 7)];

/// Which of [`EXIT_ENTRY`] read one design, because their block does not vary
/// with time. The exit channel then stands for both.
#[derive(Clone, Copy)]
pub(super) struct Tied([bool; 2]);

impl Tied {
    fn pairs(self) -> impl Iterator<Item = (usize, usize)> {
        let pairs = EXIT_ENTRY.into_iter().zip(self.0);
        pairs.filter_map(|(pair, tied)| tied.then_some(pair))
    }

    /// A direction in the channels, in the row program's primaries.
    pub(super) fn spread<const K: usize>(self, z: &[f64; K]) -> [f64; K] {
        let mut z = *z;
        for (exit, entry) in self.pairs() {
            z[entry] = z[exit];
        }
        z
    }

    pub(super) fn gather<const K: usize>(self, mut gradient: [f64; K]) -> [f64; K] {
        for (exit, entry) in self.pairs() {
            gradient[exit] += gradient[entry];
            gradient[entry] = 0.0;
        }
        gradient
    }

    pub(super) fn gather_both<const K: usize>(self, mut matrix: [[f64; K]; K]) -> [[f64; K]; K] {
        for (exit, entry) in self.pairs() {
            let moved = std::mem::replace(&mut matrix[entry], [0.0; K]);
            for (kept, moved) in matrix[exit].iter_mut().zip(moved) {
                *kept += moved;
            }
        }
        matrix.map(|row| self.gather(row))
    }
}

/// One row of a family without a link wiggle; no likelihood at weight zero.
#[derive(Clone, Copy)]
pub(crate) struct SurvivalLsRow {
    likelihood: Option<([f64; SLS_ROW_K], SurvivalExactRowKernel)>,
    tied: Tied,
}

impl ChannelRow<SLS_ROW_K> for SurvivalLsRow {
    fn gradient_hessian(&self) -> ([f64; SLS_ROW_K], [[f64; SLS_ROW_K]; SLS_ROW_K]) {
        let Some((primary, kernel)) = &self.likelihood else {
            return ([0.0; SLS_ROW_K], [[0.0; SLS_ROW_K]; SLS_ROW_K]);
        };
        let (_, gradient, hessian) = sls_row_vgh_generated(primary, kernel);
        (self.tied.gather(gradient), self.tied.gather_both(hessian))
    }

    fn third(&self, z: &[f64; SLS_ROW_K]) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
        let Some((primary, kernel)) = &self.likelihood else {
            return [[0.0; SLS_ROW_K]; SLS_ROW_K];
        };
        let third = sls_row_third_generated(primary, kernel, &self.tied.spread(z));
        self.tied.gather_both(third)
    }

    fn fourth(&self, z: &[f64; SLS_ROW_K], w: &[f64; SLS_ROW_K]) -> [[f64; SLS_ROW_K]; SLS_ROW_K] {
        let Some((primary, kernel)) = &self.likelihood else {
            return [[0.0; SLS_ROW_K]; SLS_ROW_K];
        };
        let [z, w] = [z, w].map(|direction| self.tied.spread(direction));
        self.tied.gather_both(sls_row_fourth_generated(primary, kernel, &z, &w))
    }

    fn fifth(
        &self,
        along: [&[f64; SLS_ROW_K]; 3],
    ) -> Result<[[f64; SLS_ROW_K]; SLS_ROW_K], String> {
        let Some((primary, kernel)) = &self.likelihood else {
            return Ok([[0.0; SLS_ROW_K]; SLS_ROW_K]);
        };
        let [z, w, v] = along.map(|direction| self.tied.spread(direction));
        Ok(self.tied.gather_both(sls_row_fifth_generated(primary, kernel, &z, &w, &v)))
    }
}

impl SurvivalLocationScaleFamily {
    /// What the ψ of the location and log-σ designs add to the joint criterion.
    pub(crate) fn design_motion(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        let policy = &self.policy;
        if self.x_link_wiggle.is_some() {
            design_motion::workspace::<SLS_WIGGLE_K, _>(
                self, policy, block_states, specs, hyper_layout,
            )
        } else {
            design_motion::workspace::<SLS_ROW_K, _>(
                self, policy, block_states, specs, hyper_layout,
            )
        }
    }

    fn tied(&self) -> Tied {
        Tied([&self.x_threshold_entry, &self.x_log_sigma_entry].map(Option::is_none))
    }

    /// The designs of the nine primaries. A tied entry channel has none, and
    /// neither has the rate of a block that does not vary with time.
    fn primary_designs(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        policy: &ResourcePolicy,
    ) -> Result<Vec<ChannelDesign>, String> {
        let time = [&dynamic.time_jac_entry, &dynamic.time_jac_exit, &dynamic.time_jac_deriv];
        let mut designs: Vec<ChannelDesign> = time
            .into_iter()
            .enumerate()
            .map(|(copy, design)| ChannelDesign {
                design: SharedDesign::new(design.clone()),
                block: Self::BLOCK_TIME,
                copy,
                copies: 3,
            })
            .collect();
        let location = [
            Some(&self.x_threshold),
            self.x_threshold_entry.as_ref(),
            self.x_threshold_deriv.as_ref(),
        ];
        let log_sigma = [
            Some(&self.x_log_sigma),
            self.x_log_sigma_entry.as_ref(),
            self.x_log_sigma_deriv.as_ref(),
        ];
        let blocks = [(Self::BLOCK_THRESHOLD, location), (Self::BLOCK_LOG_SIGMA, log_sigma)];
        for (block, stacked) in blocks {
            let copies = if stacked[1].is_some() { 3 } else { 1 };
            for (copy, design) in stacked.into_iter().enumerate() {
                let design = match design {
                    Some(design) => design
                        .try_to_dense_arc_with_policy("survival location-scale channel", policy)?,
                    None => Arc::new(Array2::zeros((self.n, 0))),
                };
                let design = SharedDesign::new(design);
                designs.push(ChannelDesign { design, block, copy, copies });
            }
        }
        Ok(designs)
    }

    /// The rows with a link wiggle at `dynamic`, every part divided by `exp(log_scale)`.
    ///
    /// The wiggle bends the plain index `q = −η_t·e^{−η_ls}`, so its bases are taken there.
    /// `dynamic.q_exit` and `dynamic.q_entry` are bent already.
    fn wiggle_rows(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        log_scale: f64,
    ) -> Result<LikelihoodRows<SurvivalLsWiggleRow>, String> {
        let (Some(knots), Some(degree), Some(beta)) =
            (&self.wiggle_knots, self.wiggle_degree, &dynamic.wiggle_beta)
        else {
            return Err("a link wiggle needs its knots, its degree and its coefficients".to_string());
        };
        let entry: [Array2<f64>; 5] =
            survival_wiggle_derivatives(dynamic.q_base_entry.view(), knots, degree)?;
        let exit: [Array2<f64>; 6] =
            survival_wiggle_derivatives(dynamic.q_base_exit.view(), knots, degree)?;
        if exit[0].ncols() != beta.len() {
            return Err(format!(
                "a link wiggle of {} columns has {} coefficients",
                exit[0].ncols(),
                beta.len()
            ));
        }
        let entry_bend: [Array1<f64>; 4] = std::array::from_fn(|order| entry[order + 1].dot(beta));
        let exit_bend: [Array1<f64>; 5] = std::array::from_fn(|order| exit[order + 1].dot(beta));
        let kernel = self.survival_ls_row_kernel_rescaled(dynamic, log_scale);
        let tied = self.tied();
        let rows = (0..self.n).into_par_iter().map(|row| {
            Ok::<_, String>(SurvivalLsWiggleRow {
                likelihood: kernel.row_nll_inputs_opt(row)?,
                entry_bend: bend_at(&entry_bend, row),
                exit_bend: bend_at(&exit_bend, row),
                tied,
            })
        });
        let rows = rows.collect::<Result<_, _>>()?;
        let exit = exit.into_iter().take(EXIT_ORDERS);
        Ok(LikelihoodRows {
            rows,
            basis: exit.chain(entry.into_iter().take(ENTRY_ORDERS)).map(Arc::new).collect(),
        })
    }

    /// [`Self::wiggle_rows`] and their channels.
    pub(super) fn wiggle_channels(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        log_scale: f64,
    ) -> Result<WiggleChannels, String> {
        let rows = self.wiggle_rows(dynamic, log_scale)?;
        let designs = self.primary_designs(dynamic, &self.policy)?;
        let channels = rows.reading(&designs, &self.joint_block_offsets());
        Ok((channels, rows.rows))
    }
}

/// The channels and rows of a family with a link wiggle, which give its joint Hessian and
/// the derivatives of that.
pub(super) type WiggleChannels = (Channels, Vec<SurvivalLsWiggleRow>);

/// The derivatives of `q + B(q)·β` in `q` at one row, from those of `B(q)·β`.
fn bend_at<const ORDERS: usize>(wiggle: &[Array1<f64>; ORDERS], row: usize) -> [f64; ORDERS] {
    let mut bend = wiggle.each_ref().map(|derivative| derivative[row]);
    bend[0] += 1.0;
    bend
}

impl ChannelRowFamily<SLS_ROW_K> for SurvivalLocationScaleFamily {
    type Row = SurvivalLsRow;
    const PREDICTORS: usize = 3;
    const DIRECTIONS: usize = 3;

    fn channel_designs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        policy: &ResourcePolicy,
    ) -> Result<Vec<ChannelDesign>, String> {
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily design motion")?;
        self.primary_designs(&self.build_dynamic_geometry(block_states)?, policy)
    }

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<SurvivalLsRow>, String> {
        if directions > <Self as ChannelRowFamily<SLS_ROW_K>>::DIRECTIONS {
            return Err("the row ends at its fifth derivative".to_string());
        }
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let kernel = self.survival_ls_row_kernel_rescaled(&dynamic, 0.0);
        let tied = self.tied();
        let rows = (0..self.n).into_par_iter().map(|row| {
            let likelihood = kernel.row_nll_inputs_opt(row)?;
            Ok::<_, String>(SurvivalLsRow { likelihood, tied })
        });
        Ok(LikelihoodRows {
            rows: rows.collect::<Result<_, _>>()?,
            basis: Vec::new(),
        })
    }
}

impl ChannelRowFamily<SLS_WIGGLE_K> for SurvivalLocationScaleFamily {
    type Row = SurvivalLsWiggleRow;
    const PREDICTORS: usize = 3;

    fn channel_designs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        policy: &ResourcePolicy,
    ) -> Result<Vec<ChannelDesign>, String> {
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily design motion")?;
        self.primary_designs(&self.build_dynamic_geometry(block_states)?, policy)
    }

    /// The rows are as deep for one direction as for two.
    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<SurvivalLsWiggleRow>, String> {
        if directions > 2 {
            return Err("the link-wiggle row ends at its fourth derivative".to_string());
        }
        self.wiggle_rows(&self.build_dynamic_geometry(block_states)?, 0.0)
    }
}
