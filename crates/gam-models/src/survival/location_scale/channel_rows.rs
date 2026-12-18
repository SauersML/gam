//! The survival location-scale row as a [`ChannelRow`]: the gradient of a fit, its Hessian and
//! that matrix's derivatives, and what a ψ that moves the location or the log-σ design, the shape
//! of the inverse link or that of the baseline adds to the joint criterion ([`design_motion`]),
//! all out of the row programs.

use super::far_tail::End;
use super::wiggle_row::{Bend, ENTRY_ORDERS, EXIT_ORDERS, LOCATION};
use super::*;
use crate::custom_family::CustomFamilyHyperLayout;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{ChannelRow, Motion};
use crate::gamlss::design_motion::{self, Partial, PsiMotion};
use crate::gamlss::likelihood_rows::{
    ChannelDesign, ChannelRowFamily, LikelihoodRows, PointDerivatives, PointRows,
};
use gam_linalg::pairwise_reduce::pairwise_sum;

/// The exit and the entry channel of the location and of log σ, where the block does not
/// vary with time and both read one design. The exit channel then stands for both.
#[derive(Clone, Copy)]
pub(super) struct Tied([Option<(usize, usize)>; 2]);

impl Tied {
    pub(super) const NONE: Self = Self([None; 2]);

    /// The ties of a row whose location channels start at `location` and those of log σ behind
    /// them; `invariant` says which of the two blocks doesn't vary with time.
    pub(super) fn new(location: usize, invariant: [bool; 2]) -> Self {
        Self(std::array::from_fn(|block| {
            let exit = location + 3 * block;
            invariant[block].then_some((exit, exit + 1))
        }))
    }

    /// The channel that stands for both ends, of the location and of log σ.
    pub(super) fn shared(self) -> [Option<usize>; 2] {
        self.0.map(|tie| tie.map(|(exit, _)| exit))
    }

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
        let at = |kernel: &SurvivalExactRowKernel| {
            let (_, gradient, hessian) = sls_row_vgh_generated(primary, kernel);
            (self.tied.gather(gradient), self.tied.gather_both(hessian))
        };
        far_tail::added(kernel, self.tied, || End::both(primary, &Bend::NONE), at)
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
        if kernel.ends_at_fourth {
            return Err("the partial along a link's shape ends at its fourth derivative".to_string());
        }
        let [z, w, v] = along.map(|direction| self.tied.spread(direction));
        Ok(self.tied.gather_both(sls_row_fifth_generated(primary, kernel, &z, &w, &v)))
    }
}

impl SurvivalLocationScaleFamily {
    /// What the ψ of the location and log-σ designs and the family's own add to the joint
    /// criterion.
    pub(crate) fn design_motion(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        if self.has_wiggle() {
            design_motion::workspace::<SLS_WIGGLE_K, _>(self, block_states, specs, hyper_layout)
        } else {
            design_motion::workspace::<SLS_ROW_K, _>(self, block_states, specs, hyper_layout)
        }
    }

    /// The information of the Jeffreys term, for derivatives along up to `directions`
    /// coefficient directions: the observed one in the plain scale, whatever scale the outer
    /// Hessian is factorized in. Differentiating that scaled matrix in its place would change the
    /// prior wherever the scale moves with the coefficients.
    pub(super) fn jeffreys_information(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: usize,
    ) -> Result<Box<dyn PointDerivatives>, String> {
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily Jeffreys information")?;
        let deepest = if self.has_wiggle() { 2 } else { 3 };
        if directions > deepest {
            return Err(format!("these survival rows have {deepest} derivatives of the Hessian"));
        }
        self.derivatives(block_states)
    }

    /// The loss at `block_states` in the joint coefficients.
    pub(super) fn derivatives(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Box<dyn PointDerivatives>, String> {
        self.derivatives_at(&self.build_dynamic_geometry(block_states)?, 0.0)
    }

    /// The loss at `dynamic` in the joint coefficients, divided by `exp(log_scale)`.
    pub(super) fn derivatives_at(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        log_scale: f64,
    ) -> Result<Box<dyn PointDerivatives>, String> {
        self.derivatives_of(dynamic, self.parts_at(dynamic, log_scale)?)
    }

    /// The log-likelihood at `block_states`, and the loss there in the joint coefficients.
    pub(super) fn likelihood(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Box<dyn PointDerivatives>), String> {
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let parts = self.parts_at(&dynamic, 0.0)?;
        Ok((log_likelihood_of(&parts), self.derivatives_of(&dynamic, parts)?))
    }

    /// The log-likelihood at `block_states` and its gradient in the joint coefficients.
    pub(super) fn log_likelihood_and_gradient(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let (log_likelihood, loss) = self.likelihood(block_states)?;
        Ok((log_likelihood, -loss.gradient()?))
    }

    /// The loss at `dynamic` whose rows have the likelihoods `parts`, in the joint coefficients.
    ///
    /// A wiggle's coefficients meet the index that they bend within the row, so the rows of a
    /// family with one have a program and channels of their own.
    pub(super) fn derivatives_of(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        parts: Vec<Option<SurvivalExactRowKernel>>,
    ) -> Result<Box<dyn PointDerivatives>, String> {
        if self.has_wiggle() {
            Ok(Box::new(self.wiggle_point(dynamic, parts)?))
        } else {
            Ok(Box::new(self.plain_point(dynamic, parts)))
        }
    }

    fn wiggle_point(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        parts: Vec<Option<SurvivalExactRowKernel>>,
    ) -> Result<PointRows<SLS_WIGGLE_K, SurvivalLsWiggleRow>, String> {
        let wiggles = self.wiggles(dynamic)?;
        let rows = self.wiggle_rows(dynamic, &wiggles, parts);
        Ok(self.reading(&self.wiggle_designs(wiggles), rows))
    }

    fn plain_point(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        parts: Vec<Option<SurvivalExactRowKernel>>,
    ) -> PointRows<SLS_ROW_K, SurvivalLsRow> {
        self.reading(&self.plain_designs(), self.plain_rows(dynamic, parts))
    }

    fn reading<const K: usize, R: ChannelRow<K> + Send + Sync>(
        &self,
        designs: &[ChannelDesign],
        rows: Vec<R>,
    ) -> PointRows<K, R> {
        let rows = LikelihoodRows { rows, basis: Vec::new() };
        let channels = rows.reading(designs, &self.joint_block_offsets());
        PointRows { channels, rows: rows.rows }
    }

    /// [`ChannelRowFamily::own_motion`]. The shape parameters of the inverse link come first, in the
    /// link's own order, and move the likelihood (#2904). Those of the parametric baseline follow
    /// and move the time channels (#3413). `point` makes the loss of rows with given likelihoods.
    fn motion_of_a_shape<const K: usize, R: ChannelRow<K> + Send + Sync>(
        &self,
        block_states: &[ParameterBlockState],
        axes: &[usize],
        point: impl FnOnce(
            &SurvivalDynamicGeometry,
            Vec<Option<SurvivalExactRowKernel>>,
        ) -> Result<PointRows<K, R>, String>,
    ) -> Result<PsiMotion<K, R>, String> {
        let links = self.link_param_axis_count();
        if axes.iter().any(|&axis| axis >= links) {
            let shapes: Option<Vec<usize>> =
                axes.iter().map(|axis| axis.checked_sub(links)).collect();
            // A link and a baseline move nothing together: neither reads the other.
            return Ok(PsiMotion::Channels(match shapes {
                Some(shapes) => self.baseline_motion(&shapes)?,
                None => Motion::of_values(Vec::new()),
            }));
        }
        if self.x_link_wiggle.is_some() {
            return Err(SurvivalLocationScaleError::InvalidConfiguration {
                reason: "inverse-link shape hyper axes are not available with a link wiggle block"
                    .to_string(),
            }
            .into());
        }
        let dynamic = self.build_dynamic_geometry(block_states)?;
        let parts = self.each_row(|row| self.link_shape_partial(&dynamic, row, axes))?;
        let value = -log_likelihood_of(&parts);
        Ok(PsiMotion::Likelihood(Partial { value, loss: point(&dynamic, parts)? }))
    }

    /// The likelihood of every row at `dynamic`, its parts divided by `exp(log_scale)`.
    fn parts_at(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        log_scale: f64,
    ) -> Result<Vec<Option<SurvivalExactRowKernel>>, String> {
        let factor = (-log_scale).exp();
        self.each_row(|row| {
            let state = self.row_predictor_state_at(dynamic, row);
            Ok(self.exact_row_kernel(row, state)?.map(|parts| parts.scaled(factor)))
        })
    }

    /// `of` at every row.
    pub(super) fn each_row<T: Send>(
        &self,
        of: impl Fn(usize) -> Result<T, String> + Send + Sync,
    ) -> Result<Vec<T>, String> {
        let rows = (0..self.n).into_par_iter().with_min_len(Self::EVALUATE_PARALLEL_ROW_THRESHOLD);
        rows.map(of).collect()
    }

    /// The ties of a row whose location channels start at `location`.
    fn tied(&self, location: usize) -> Tied {
        Tied::new(location, [self.x_threshold_entry.is_none(), self.x_log_sigma_entry.is_none()])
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
    fn covariate_designs(&self) -> Vec<ChannelDesign> {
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
                // The dense copy is made once and stays with the design. One that has no room is
                // read through the design's own products.
                let design = match design {
                    Some(design) => design
                        .try_to_dense_arc("survival location-scale channel")
                        .map_or_else(|_| SharedDesign::new(design), SharedDesign::new),
                    None => SharedDesign::new(Array2::zeros((self.n, 0))),
                };
                designs.push(ChannelDesign { design, block, first: 0, copy, copies });
            }
        }
        designs
    }

    /// The time and the link wiggle at `dynamic`, where the family has them. Each bends a
    /// plain index, so its basis is taken there; the other indices of `dynamic` are bent.
    fn wiggles(&self, dynamic: &SurvivalDynamicGeometry) -> Result<[Option<BentRows>; 2], String> {
        let of = |wiggle: &Option<Wiggle>, ends| {
            wiggle.as_ref().map(|wiggle| BentRows::at(wiggle, ends)).transpose()
        };
        Ok([
            of(&dynamic.time_wiggle, [&dynamic.h_base_exit, &dynamic.h_base_entry])?,
            of(&dynamic.link_wiggle, [&dynamic.q_base_exit, &dynamic.q_base_entry])?,
        ])
    }

    /// The designs of the channels of a [`SurvivalLsWiggleRow`]. A wiggle that the family
    /// doesn't have brings channels without coefficients.
    fn wiggle_designs(&self, [time, link]: [Option<BentRows>; 2]) -> Vec<ChannelDesign> {
        let taylor = |wiggle: Option<BentRows>, block: usize, first: usize| {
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
        designs.extend(self.covariate_designs());
        designs.extend(taylor(link, link_block, 0));
        designs
    }

    /// The rows of a family with a wiggle at `dynamic`, with the likelihoods `parts`.
    fn wiggle_rows(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        wiggles: &[Option<BentRows>; 2],
        parts: Vec<Option<SurvivalExactRowKernel>>,
    ) -> Vec<SurvivalLsWiggleRow> {
        let tied = self.tied(LOCATION);
        let rows = parts.into_par_iter().enumerate().map(|(row, parts)| {
            let mut primary = dynamic.primaries(row);
            primary[2] = dynamic.time_base_derivative_exit[row];
            let [time, link] = wiggles
                .each_ref()
                .map(|wiggle| wiggle.as_ref().map_or(Bend::NONE, |wiggle| wiggle.bend(row)));
            let likelihood = parts.map(|parts| (primary, parts));
            SurvivalLsWiggleRow { likelihood, time, link, tied }
        });
        rows.collect()
    }

    /// [`Self::wiggle_rows`] for a family without a wiggle.
    fn plain_rows(
        &self,
        dynamic: &SurvivalDynamicGeometry,
        parts: Vec<Option<SurvivalExactRowKernel>>,
    ) -> Vec<SurvivalLsRow> {
        let tied = self.tied(3);
        let rows = parts.into_par_iter().enumerate().map(|(row, parts)| {
            let likelihood = parts.map(|parts| (dynamic.primaries(row), parts));
            SurvivalLsRow { likelihood, tied }
        });
        rows.collect()
    }

    fn plain_designs(&self) -> Vec<ChannelDesign> {
        self.time_designs().into_iter().chain(self.covariate_designs()).collect()
    }
}

/// The log-likelihood of rows with these parts.
fn log_likelihood_of(parts: &[Option<SurvivalExactRowKernel>]) -> f64 {
    let values = parts.iter().map(|parts| parts.map_or(0.0, |parts| parts.log_likelihood));
    pairwise_sum(&values.collect::<Vec<f64>>())
}

/// A monotone wiggle at every row's exit and entry index.
struct BentRows {
    /// The derivatives of its basis that the Taylor channels read, exit before entry.
    bases: Vec<Array2<f64>>,
    /// The derivatives of the bent index in the plain one, from the first on.
    exit: [Array1<f64>; EXIT_ORDERS],
    entry: [Array1<f64>; ENTRY_ORDERS],
}

impl BentRows {
    fn at(wiggle: &Wiggle, [exit, entry]: [&Array1<f64>; 2]) -> Result<Self, String> {
        let (exit_bases, [_, exit @ ..]) = wiggle.bend::<{ EXIT_ORDERS + 1 }>(exit)?;
        let (entry_bases, [_, entry @ ..]) = wiggle.bend::<{ ENTRY_ORDERS + 1 }>(entry)?;
        let exit_bases = exit_bases.into_iter().take(EXIT_ORDERS);
        let entry_bases = entry_bases.into_iter().take(ENTRY_ORDERS);
        Ok(Self { bases: exit_bases.chain(entry_bases).collect(), exit, entry })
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
    ) -> Result<Vec<ChannelDesign>, String> {
        assert_eq!(block_states.len(), specs.len(), "one state per block");
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily design motion")?;
        Ok(self.plain_designs())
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
        let rows = self.plain_rows(&dynamic, self.parts_at(&dynamic, 0.0)?);
        Ok(LikelihoodRows { rows, basis: Vec::new() })
    }

    fn own_motion(
        &self,
        block_states: &[ParameterBlockState],
        axes: &[usize],
    ) -> Result<PsiMotion<SLS_ROW_K, SurvivalLsRow>, String> {
        self.motion_of_a_shape(block_states, axes, |dynamic, parts| {
            Ok(self.plain_point(dynamic, parts))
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
    ) -> Result<Vec<ChannelDesign>, String> {
        self.validate_joint_specs(specs, "SurvivalLocationScaleFamily design motion")?;
        let wiggles = self.wiggles(&self.build_dynamic_geometry(block_states)?)?;
        Ok(self.wiggle_designs(wiggles))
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
        let rows = self.wiggle_rows(&dynamic, &wiggles, self.parts_at(&dynamic, 0.0)?);
        Ok(LikelihoodRows { rows, basis: Vec::new() })
    }

    fn own_motion(
        &self,
        block_states: &[ParameterBlockState],
        axes: &[usize],
    ) -> Result<PsiMotion<SLS_WIGGLE_K, SurvivalLsWiggleRow>, String> {
        self.motion_of_a_shape(block_states, axes, |dynamic, parts| {
            self.wiggle_point(dynamic, parts)
        })
    }
}
