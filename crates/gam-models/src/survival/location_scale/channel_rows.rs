//! The survival location-scale row as a [`ChannelRow`]: what a ψ that moves the
//! location or the log-σ design adds to the joint criterion comes from
//! [`design_motion`], out of the row programs that give the Hessian.

use super::wiggle_row::{Bend, ENTRY_ORDERS, EXIT_ORDERS, LOCATION};
use super::*;
use crate::custom_family::CustomFamilyHyperLayout;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{ChannelRow, Channels};
use crate::gamlss::design_motion;
use crate::gamlss::likelihood_rows::{
    ChannelDesign, ChannelRowFamily, JeffreysInformation, LikelihoodRows, RowInformation,
};
use gam_runtime::resource::ResourcePolicy;

/// The exit and the entry channel of the location and of log σ, where the block does not
/// vary with time and both read one design. The exit channel then stands for both.
#[derive(Clone, Copy)]
pub(super) struct Tied([Option<(usize, usize)>; 2]);

impl Tied {
    pub(super) const NONE: Self = Self([None; 2]);

    fn pairs(self) -> impl Iterator<Item = (usize, usize)> {
        self.0.into_iter().flatten()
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

/// One row of a family without a wiggle; no likelihood at weight zero.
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
        if self.has_wiggle() {
            design_motion::workspace::<SLS_WIGGLE_K, _>(
                self, policy, block_states, specs, hyper_layout,
            )
        } else {
            design_motion::workspace::<SLS_ROW_K, _>(
                self, policy, block_states, specs, hyper_layout,
            )
        }
    }

    /// The information of the Jeffreys term, for derivatives along up to `directions`
    /// coefficient directions: the observed one in the plain scale, whatever scale the outer
    /// Hessian is factorized in.
    pub(super) fn jeffreys_information(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: usize,
    ) -> Result<Box<dyn JeffreysInformation>, String> {
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily Jeffreys information")?;
        let deepest = if self.has_wiggle() { 2 } else { 3 };
        if directions > deepest {
            return Err(format!("these survival rows have {deepest} derivatives of the Hessian"));
        }
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let parts = self.parts_at(&dynamic, 0.0);
        if self.has_wiggle() {
            let (channels, rows) = self.wiggle_channels_of(&dynamic, parts)?;
            Ok(Box::new(RowInformation::<SLS_WIGGLE_K, _> { channels, rows }))
        } else {
            let (channels, rows) = self.plain_channels_of(&dynamic, parts)?;
            Ok(Box::new(RowInformation::<SLS_ROW_K, _> { channels, rows }))
        }
    }

    /// The ties of a row whose location channels start at `location`.
    fn tied(&self, location: usize) -> Tied {
        let tie = |entry: &Option<DesignMatrix>, exit| entry.is_none().then_some((exit, exit + 1));
        Tied([tie(&self.x_threshold_entry, location), tie(&self.x_log_sigma_entry, location + 3)])
    }

    /// The designs of the time transform at entry, at exit and of its rate, without the
    /// columns that its wiggle bends it with.
    fn time_designs(&self) -> [ChannelDesign; 3] {
        let own = self.time_wiggle_range().start;
        let designs = [&self.x_time_entry, &self.x_time_exit, &self.x_time_deriv];
        std::array::from_fn(|copy| {
            let design = designs[copy];
            let design = if self.time_wiggle_ncols == 0 {
                design.clone()
            } else {
                Arc::new(design.slice(s![.., ..own]).to_owned())
            };
            ChannelDesign {
                design: SharedDesign::new(design),
                block: Self::BLOCK_TIME,
                first: 0,
                copy,
                copies: 3,
            }
        })
    }

    /// The designs of the location and of log σ, each at exit, at entry and of its rate. A
    /// tied entry channel has none, and neither has the rate of a block that does not vary
    /// with time.
    fn covariate_designs(&self, policy: &ResourcePolicy) -> Result<Vec<ChannelDesign>, String> {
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
        let mut designs = Vec::with_capacity(6);
        for (block, stacked) in blocks {
            let copies = if stacked[1].is_some() { 3 } else { 1 };
            for (copy, design) in stacked.into_iter().enumerate() {
                let design = match design {
                    Some(design) => design
                        .try_to_dense_arc_with_policy("survival location-scale channel", policy)?,
                    None => Arc::new(Array2::zeros((self.n, 0))),
                };
                let design = SharedDesign::new(design);
                designs.push(ChannelDesign { design, block, first: 0, copy, copies });
            }
        }
        Ok(designs)
    }

    /// The time and the link wiggle at `dynamic`, where the family has them. Each bends a
    /// plain index, so its basis is taken there; the other indices of `dynamic` are bent.
    fn wiggles(&self, dynamic: &SurvivalDynamicGeometry) -> Result<[Option<Wiggle>; 2], String> {
        let of = |ends: [&Array1<f64>; 2],
                  beta: &Option<Array1<f64>>,
                  knots: &Option<Array1<f64>>,
                  degree: Option<usize>| {
            let Some(beta) = beta else { return Ok(None) };
            let (Some(knots), Some(degree)) = (knots, degree) else {
                return Err("a wiggle needs its knots and its degree".to_string());
            };
            Wiggle::at(ends, knots, degree, beta).map(Some)
        };
        Ok([
            of(
                [&dynamic.h_base_exit, &dynamic.h_base_entry],
                &dynamic.time_wiggle_beta,
                &self.time_wiggle_knots,
                self.time_wiggle_degree,
            )?,
            of(
                [&dynamic.q_base_exit, &dynamic.q_base_entry],
                &dynamic.wiggle_beta,
                &self.wiggle_knots,
                self.wiggle_degree,
            )?,
        ])
    }

    /// The designs of the channels of a [`SurvivalLsWiggleRow`]. A wiggle that the family
    /// doesn't have brings channels without coefficients.
    fn wiggle_designs(
        &self,
        [time, link]: [Option<Wiggle>; 2],
        policy: &ResourcePolicy,
    ) -> Result<Vec<ChannelDesign>, String> {
        let taylor = |wiggle: Option<Wiggle>, block: usize, first: usize| {
            let bases = match wiggle {
                Some(wiggle) => wiggle.bases,
                None => vec![Array2::zeros((self.n, 0)); EXIT_ORDERS + ENTRY_ORDERS],
            };
            bases.into_iter().map(move |basis| ChannelDesign {
                design: SharedDesign::new(Arc::new(basis)),
                block,
                first,
                copy: 0,
                copies: 1,
            })
        };
        let link_block =
            if link.is_some() { Self::BLOCK_LINK_WIGGLE } else { Self::BLOCK_LOG_SIGMA };
        let mut designs = Vec::with_capacity(SLS_WIGGLE_K);
        designs.extend(self.time_designs());
        designs.extend(taylor(time, Self::BLOCK_TIME, self.time_wiggle_range().start));
        designs.extend(self.covariate_designs(policy)?);
        designs.extend(taylor(link, link_block, 0));
        Ok(designs)
    }

    /// The rows of a family with a wiggle at `dynamic`, with the likelihood that `parts`
    /// gives each of them.
    fn wiggle_rows(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        wiggles: &[Option<Wiggle>; 2],
        parts: impl Fn(usize) -> Result<Option<SurvivalExactRowKernel>, String> + Sync,
    ) -> Result<Vec<SurvivalLsWiggleRow>, String> {
        let kernel = self.survival_ls_row_kernel_rescaled(dynamic, 0.0);
        let tied = self.tied(LOCATION);
        let rows = (0..self.n).into_par_iter().map(|row| {
            let mut primary = kernel.row_primary_values(row);
            primary[2] = dynamic.time_base_derivative_exit[row];
            let [time, link] = wiggles
                .each_ref()
                .map(|wiggle| wiggle.as_ref().map_or(Bend::NONE, |wiggle| wiggle.bend(row)));
            let likelihood = parts(row)?.map(|parts| (primary, parts));
            Ok(SurvivalLsWiggleRow { likelihood, time, link, tied })
        });
        rows.collect()
    }

    /// The channels and rows of a family with a wiggle at `dynamic`, every part divided by
    /// `exp(log_scale)`.
    pub(super) fn wiggle_channels(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        log_scale: f64,
    ) -> Result<(Channels, Vec<SurvivalLsWiggleRow>), String> {
        self.wiggle_channels_of(dynamic, self.parts_at(dynamic, log_scale))
    }

    /// The channels of a family with a wiggle at `dynamic`, and its rows with the likelihood
    /// that `parts` gives each of them.
    pub(super) fn wiggle_channels_of(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        parts: impl Fn(usize) -> Result<Option<SurvivalExactRowKernel>, String> + Sync,
    ) -> Result<(Channels, Vec<SurvivalLsWiggleRow>), String> {
        let wiggles = self.wiggles(dynamic)?;
        let rows = self.wiggle_rows(dynamic, &wiggles, parts)?;
        let designs = self.wiggle_designs(wiggles, &self.policy)?;
        Ok(self.reading(&designs, rows))
    }

    /// [`Self::wiggle_channels_of`] for a family without a wiggle.
    pub(super) fn plain_channels_of(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        parts: impl Fn(usize) -> Result<Option<SurvivalExactRowKernel>, String> + Sync,
    ) -> Result<(Channels, Vec<SurvivalLsRow>), String> {
        let rows = self.plain_rows(dynamic, parts)?;
        Ok(self.reading(&self.plain_designs(&self.policy)?, rows))
    }

    fn plain_designs(&self, policy: &ResourcePolicy) -> Result<Vec<ChannelDesign>, String> {
        let time = self.time_designs().into_iter();
        Ok(time.chain(self.covariate_designs(policy)?).collect())
    }

    fn plain_rows(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        parts: impl Fn(usize) -> Result<Option<SurvivalExactRowKernel>, String> + Sync,
    ) -> Result<Vec<SurvivalLsRow>, String> {
        let kernel = self.survival_ls_row_kernel_rescaled(dynamic, 0.0);
        let tied = self.tied(3);
        let rows = (0..self.n).into_par_iter().map(|row| {
            let likelihood = parts(row)?.map(|parts| (kernel.row_primary_values(row), parts));
            Ok(SurvivalLsRow { likelihood, tied })
        });
        rows.collect()
    }

    fn reading<R: Sync>(&self, designs: &[ChannelDesign], rows: Vec<R>) -> (Channels, Vec<R>) {
        let rows = LikelihoodRows { rows, basis: Vec::new() };
        let channels = rows.reading(designs, &self.joint_block_offsets());
        (channels, rows.rows)
    }

    /// The likelihood of a row at `dynamic`, its parts divided by `exp(log_scale)`.
    fn parts_at<'a>(
        &'a self,
        dynamic: &'a SurvivalDynamicGeometry,
        log_scale: f64,
    ) -> impl Fn(usize) -> Result<Option<SurvivalExactRowKernel>, String> + Sync + 'a {
        let factor = (-log_scale).exp();
        move |row| {
            let state = self.row_predictor_state_at(dynamic, row);
            Ok(self.exact_row_kernel(row, state)?.map(|parts| parts.scaled(factor)))
        }
    }
}

/// A monotone wiggle at every row's exit and entry index.
struct Wiggle {
    /// The derivatives of its basis that the Taylor channels read, exit before entry.
    bases: Vec<Array2<f64>>,
    /// The derivatives of the bent index in the plain one, from the first on.
    exit: [Array1<f64>; EXIT_ORDERS],
    entry: [Array1<f64>; ENTRY_ORDERS],
}

impl Wiggle {
    fn at(
        [exit, entry]: [&Array1<f64>; 2],
        knots: &Array1<f64>,
        degree: usize,
        beta: &Array1<f64>,
    ) -> Result<Self, String> {
        let exit: [Array2<f64>; EXIT_ORDERS + 1] =
            survival_wiggle_derivatives(exit.view(), knots, degree)?;
        let entry: [Array2<f64>; ENTRY_ORDERS + 1] =
            survival_wiggle_derivatives(entry.view(), knots, degree)?;
        if exit[0].ncols() != beta.len() {
            return Err(format!(
                "a wiggle of {} columns has {} coefficients",
                exit[0].ncols(),
                beta.len()
            ));
        }
        // The plain index itself has the slope one.
        let derivative = |basis: &Array2<f64>, order: usize| {
            basis.dot(beta) + if order == 1 { 1.0 } else { 0.0 }
        };
        Ok(Self {
            exit: std::array::from_fn(|k| derivative(&exit[k + 1], k + 1)),
            entry: std::array::from_fn(|k| derivative(&entry[k + 1], k + 1)),
            bases: exit
                .into_iter()
                .take(EXIT_ORDERS)
                .chain(entry.into_iter().take(ENTRY_ORDERS))
                .collect(),
        })
    }

    fn bend(&self, row: usize) -> Bend {
        Bend {
            exit: self.exit.each_ref().map(|derivative| derivative[row]),
            entry: self.entry.each_ref().map(|derivative| derivative[row]),
        }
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
        assert_eq!(block_states.len(), specs.len(), "one state per block");
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily design motion")?;
        self.plain_designs(policy)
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
        let rows = self.plain_rows(&dynamic, self.parts_at(&dynamic, 0.0))?;
        Ok(LikelihoodRows { rows, basis: Vec::new() })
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
        self.wiggle_designs(self.wiggles(&self.build_dynamic_geometry(block_states)?)?, policy)
    }

    /// The rows are as deep for one direction as for two.
    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<SurvivalLsWiggleRow>, String> {
        if directions > 2 {
            return Err("a row with a wiggle ends at its fourth derivative".to_string());
        }
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let wiggles = self.wiggles(&dynamic)?;
        let rows = self.wiggle_rows(&dynamic, &wiggles, self.parts_at(&dynamic, 0.0))?;
        Ok(LikelihoodRows { rows, basis: Vec::new() })
    }
}
