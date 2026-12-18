//! The survival location-scale row as a [`ChannelRow`]: what a ψ that moves the
//! location or the log-σ design adds to the joint criterion comes from
//! [`design_motion`], out of the row programs that give the Hessian.

use super::*;
use crate::custom_family::CustomFamilyHyperLayout;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::ChannelRow;
use crate::gamlss::design_motion;
use crate::gamlss::likelihood_rows::{ChannelDesign, ChannelRowFamily, LikelihoodRows};
use crate::outer_subsample::OuterScoreSubsample;
use gam_runtime::resource::ResourcePolicy;

/// The exit and the entry channel of the location and of log σ.
const EXIT_ENTRY: [(usize, usize); 2] = [(3, 4), (6, 7)];

/// Which of [`EXIT_ENTRY`] read one design, because their block does not vary
/// with time. The exit channel then stands for both.
#[derive(Clone, Copy)]
struct Tied([bool; 2]);

impl Tied {
    fn pairs(self) -> impl Iterator<Item = (usize, usize)> {
        let pairs = EXIT_ENTRY.into_iter().zip(self.0);
        pairs.filter_map(|(pair, tied)| tied.then_some(pair))
    }

    /// A direction in the channels, in the row program's primaries.
    fn spread<const K: usize>(self, z: &[f64; K]) -> [f64; K] {
        let mut z = *z;
        for (exit, entry) in self.pairs() {
            z[entry] = z[exit];
        }
        z
    }

    fn gather<const K: usize>(self, mut gradient: [f64; K]) -> [f64; K] {
        for (exit, entry) in self.pairs() {
            gradient[exit] += gradient[entry];
            gradient[entry] = 0.0;
        }
        gradient
    }

    fn gather_both<const K: usize>(self, mut matrix: [[f64; K]; K]) -> [[f64; K]; K] {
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
    /// Read by the fifth derivative alone.
    fifth: Option<SlsFifthEntries>,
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
        let fifth = self.fifth.as_ref().ok_or("the row was built without its fifth derivative")?;
        let [z, w, v] = along.map(|direction| self.tied.spread(direction));
        let fifth = sls_row_fifth_generated(primary, kernel, fifth, &z, &w, &v);
        Ok(self.tied.gather_both(fifth))
    }
}

/// Taylor coefficients of the link wiggle that a row reads: `0..=4` at the exit
/// index, whose rate factor `1 + B′(q)·β_w` asks for one more, `0..=3` at entry.
const EXIT_ORDERS: usize = 5;
const ENTRY_ORDERS: usize = 4;
/// The nine primaries and those Taylor coefficients.
const SLS_WIGGLE_K: usize = SLS_ROW_K + EXIT_ORDERS + ENTRY_ORDERS;
/// The amplitudes of [`SurvivalLsWiggleRow::evaluate`]: one for each Taylor
/// coefficient, zero at the current wiggle, and one for the current wiggle.
const AMPLITUDES: usize = EXIT_ORDERS + ENTRY_ORDERS + 1;
const PROGRAM_K: usize = SLS_ROW_K + AMPLITUDES;

/// One row of a family with a link wiggle.
#[derive(Clone, Copy)]
pub(crate) struct SurvivalLsWiggleRow {
    likelihood: Option<([f64; SLS_ROW_K], SurvivalExactRowKernel)>,
    /// The current wiggle's derivatives from its value on, at the entry index and
    /// at the exit index.
    entry: [f64; 5],
    exit: [f64; 6],
    tied: Tied,
}

impl SurvivalLsWiggleRow {
    /// Run the wiggle's row program on the basis `1, δ, δ²/2, …` in the distance
    /// `δ` from the row's own index, whose amplitudes are Taylor coefficients.
    fn evaluate<T>(
        &self,
        program: impl FnOnce(
            &[f64; SLS_ROW_K],
            &[f64; AMPLITUDES],
            &SurvivalExactRowKernel,
            &SlsWiggleRowBasis<'_>,
        ) -> T,
    ) -> Option<T> {
        let (primary, kernel) = self.likelihood.as_ref()?;
        let current = AMPLITUDES - 1;
        let mut amplitudes = [0.0; AMPLITUDES];
        amplitudes[current] = 1.0;
        let mut entry = [[0.0; AMPLITUDES]; 5];
        let mut exit = [[0.0; AMPLITUDES]; 6];
        for (order, basis) in entry.iter_mut().enumerate() {
            if order < ENTRY_ORDERS {
                basis[EXIT_ORDERS + order] = 1.0;
            }
            basis[current] = self.entry[order];
        }
        for (order, basis) in exit.iter_mut().enumerate() {
            if order < EXIT_ORDERS {
                basis[order] = 1.0;
            }
            basis[current] = self.exit[order];
        }
        let basis = SlsWiggleRowBasis {
            b_u0: entry.each_ref().map(|basis| basis.as_slice()),
            b_u1: exit.each_ref().map(|basis| basis.as_slice()),
        };
        Some(program(primary, &amplitudes, kernel, &basis))
    }

    /// A channel direction, along which the current wiggle's amplitude rests.
    fn direction(&self, z: &[f64; SLS_WIGGLE_K]) -> [f64; PROGRAM_K] {
        let z = self.tied.spread(z);
        std::array::from_fn(|c| z.get(c).copied().unwrap_or(0.0))
    }

    /// The channels' part of the program's row-major matrix.
    fn channels(&self, matrix: Option<Vec<f64>>) -> [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] {
        matrix.map_or([[0.0; SLS_WIGGLE_K]; SLS_WIGGLE_K], |matrix| {
            self.tied.gather_both(std::array::from_fn(|c| {
                std::array::from_fn(|d| matrix[c * PROGRAM_K + d])
            }))
        })
    }
}

impl ChannelRow<SLS_WIGGLE_K> for SurvivalLsWiggleRow {
    fn gradient_hessian(&self) -> ([f64; SLS_WIGGLE_K], [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K]) {
        let (gradient, hessian) = self
            .evaluate(|primary, amplitudes, kernel, basis| {
                let mut scratch = SlsWiggleOrder2Scratch::new();
                sls_wiggle_row_order2(primary, amplitudes, kernel, basis, &mut scratch);
                (scratch.gradient, scratch.hessian)
            })
            .unzip();
        let gradient = gradient.map_or([0.0; SLS_WIGGLE_K], |gradient| {
            self.tied.gather(std::array::from_fn(|c| gradient[c]))
        });
        (gradient, self.channels(hessian))
    }

    fn third(&self, z: &[f64; SLS_WIGGLE_K]) -> [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] {
        let z = self.direction(z);
        self.channels(self.evaluate(|primary, amplitudes, kernel, basis| {
            let mut scratch = SlsWiggleThirdScratch::new();
            sls_wiggle_row_third(primary, amplitudes, kernel, basis, &z, &mut scratch);
            scratch.third
        }))
    }

    fn fourth(
        &self,
        z: &[f64; SLS_WIGGLE_K],
        w: &[f64; SLS_WIGGLE_K],
    ) -> [[f64; SLS_WIGGLE_K]; SLS_WIGGLE_K] {
        let [z, w] = [z, w].map(|direction| self.direction(direction));
        self.channels(self.evaluate(|primary, amplitudes, kernel, basis| {
            let mut scratch = SlsWiggleFourthScratch::new();
            sls_wiggle_row_fourth(primary, amplitudes, kernel, basis, &z, &w, &mut scratch);
            scratch.fourth
        }))
    }
}

impl SurvivalLocationScaleFamily {
    /// What the ψ of the location and log-σ designs add to the joint criterion.
    pub(crate) fn design_motion(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        subsample: Option<Arc<OuterScoreSubsample>>,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        let policy = &self.policy;
        if self.x_link_wiggle.is_some() {
            design_motion::workspace::<SLS_WIGGLE_K, _>(
                self, policy, block_states, specs, hyper_layout, subsample,
            )
        } else {
            design_motion::workspace::<SLS_ROW_K, _>(
                self, policy, block_states, specs, hyper_layout, subsample,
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
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        policy: &ResourcePolicy,
    ) -> Result<Vec<ChannelDesign>, String> {
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily design motion")?;
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let time = [dynamic.time_jac_entry, dynamic.time_jac_exit, dynamic.time_jac_deriv];
        let mut designs: Vec<ChannelDesign> = time
            .into_iter()
            .enumerate()
            .map(|(copy, design)| ChannelDesign {
                design: SharedDesign::new(design),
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
        self.primary_designs(block_states, specs, policy)
    }

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<SurvivalLsRow>, String> {
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let kernel = self.survival_ls_row_kernel_rescaled(&dynamic, 0.0);
        let tied = self.tied();
        let rows = (0..self.n).into_par_iter().map(|row| {
            let (likelihood, fifth) = if directions > 2 {
                let inputs = kernel.row_nll_fifth_inputs_opt(row)?;
                inputs
                    .map(|(primary, kernel, fifth)| ((primary, kernel), fifth))
                    .unzip()
            } else {
                (kernel.row_nll_inputs_opt(row)?, None)
            };
            Ok::<_, String>(SurvivalLsRow { likelihood, fifth, tied })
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
        self.primary_designs(block_states, specs, policy)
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
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let SurvivalLsWiggleRowKernel { base, betaw, b_u0, b_u1, .. } =
            SurvivalLsWiggleRowKernel::new(self, &dynamic, 0.0)?;
        let betaw = Array1::from(betaw);
        let entry = b_u0.each_ref().map(|basis| basis.dot(&betaw));
        let exit = b_u1.each_ref().map(|basis| basis.dot(&betaw));
        let tied = self.tied();
        let rows = (0..self.n).into_par_iter().map(|row| {
            Ok::<_, String>(SurvivalLsWiggleRow {
                likelihood: base.row_nll_inputs_opt(row)?,
                entry: entry.each_ref().map(|values| values[row]),
                exit: exit.each_ref().map(|values| values[row]),
                tied,
            })
        });
        let rows = rows.collect::<Result<_, _>>()?;
        let exit = b_u1.into_iter().take(EXIT_ORDERS);
        Ok(LikelihoodRows {
            rows,
            basis: exit.chain(b_u0.into_iter().take(ENTRY_ORDERS)).map(Arc::new).collect(),
        })
    }
}
