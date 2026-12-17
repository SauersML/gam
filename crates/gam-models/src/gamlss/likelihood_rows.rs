//! The likelihood rows of a family at one set of block states, and the joint
//! Hessian of a family with a monotone wiggle from one evaluation of them.

use super::channel_rows::{Channels, SharedChannels};
use super::*;
use std::sync::OnceLock;

/// The likelihood rows at one set of block states, and the bases
/// `B(q0), B′(q0), …` that their wiggle channels read; none without a wiggle.
pub(crate) struct LikelihoodRows<R> {
    pub(crate) rows: Vec<R>,
    pub(crate) basis: Vec<Array2<f64>>,
}

impl<R: Copy + Sync> LikelihoodRows<R> {
    pub(crate) fn channels<'a>(&'a self, blocks: &[&'a Array2<f64>]) -> Channels<'a> {
        Channels::new(blocks, &self.basis)
    }

    pub(crate) fn row(&self) -> impl Fn(usize) -> Result<R, String> + Sync + '_ {
        move |i| Ok(self.rows[i])
    }

    /// The gradient of the loss.
    pub(crate) fn gradient<const K: usize>(
        &self,
        blocks: &[&Array2<f64>],
    ) -> Result<Array1<f64>, String>
    where
        R: ChannelRow<K>,
    {
        channel_rows::gradient::<K, R>(&self.channels(blocks), self.row())
    }

    /// The gradient and Hessian of the loss.
    pub(crate) fn gradient_hessian<const K: usize>(
        &self,
        blocks: &[&Array2<f64>],
    ) -> Result<(Array1<f64>, Array2<f64>), String>
    where
        R: ChannelRow<K>,
    {
        channel_rows::gradient_hessian::<K, R>(&self.channels(blocks), self.row())
    }

    /// The derivative of the Hessian along `u`.
    pub(crate) fn hessian_along<const K: usize>(
        &self,
        blocks: &[&Array2<f64>],
        u: &Array1<f64>,
    ) -> Result<Array2<f64>, String>
    where
        R: ChannelRow<K>,
    {
        channel_rows::hessian_along::<K, R>(&self.channels(blocks), u, self.row())
    }

    /// The second derivative of the Hessian along `u` and `v`.
    pub(crate) fn hessian_along_both<const K: usize>(
        &self,
        blocks: &[&Array2<f64>],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String>
    where
        R: ChannelRow<K>,
    {
        channel_rows::hessian_along_both::<K, R>(&self.channels(blocks), u, v, self.row())
    }
}

/// The design one channel reads and the block whose coefficients it takes. A
/// block's ψ derivatives may stack several copies of the data's rows; `copy` is
/// the channel's among those `copies`.
pub(crate) struct ChannelDesign {
    pub(crate) design: Arc<Array2<f64>>,
    pub(crate) block: usize,
    pub(crate) copy: usize,
    pub(crate) copies: usize,
}

/// A family whose likelihood row reads the predictors of its first blocks and,
/// where it has one, a monotone wiggle on top of them.
pub(crate) trait ChannelRowFamily<const K: usize>:
    CustomFamily + Clone + Send + Sync + 'static
{
    type Row: ChannelRow<K> + Copy + Send + Sync;

    /// How many blocks bring a design of their own.
    const PREDICTORS: usize;

    /// The most coefficient directions [`Self::likelihood_rows`] goes to. The
    /// third is for a Jeffreys information that is the observed Hessian.
    const DIRECTIONS: usize = 2;

    /// The designs of the channels before the wiggle's, in block order. By
    /// default each predictor block is one channel.
    fn channel_designs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        policy: &gam_runtime::resource::ResourcePolicy,
    ) -> Result<Vec<ChannelDesign>, String> {
        assert_eq!(block_states.len(), specs.len(), "one state per block");
        let predictors = specs[..Self::PREDICTORS].iter().enumerate();
        predictors
            .map(|(block, spec)| {
                Ok(ChannelDesign {
                    design: spec.design.try_to_dense_arc_with_policy(&spec.name, policy)?,
                    block,
                    copy: 0,
                    copies: 1,
                })
            })
            .collect()
    }

    /// The rows at `block_states`, deep enough for the Hessian and its
    /// derivatives along up to `directions` coefficient directions.
    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<Self::Row>, String>;
}

/// The matrix-free joint Hessian at fixed block states, with its derivatives.
pub(crate) struct WiggleHessianWorkspace<const K: usize, F: ChannelRowFamily<K>> {
    family: F,
    block_states: Vec<ParameterBlockState>,
    /// The designs are shared, so this costs no copy of them.
    specs: Vec<ParameterBlockSpec>,
    blocks: Vec<SharedDesign>,
    /// Horvitz–Thompson weights of an outer row subsample. The value Hessian and
    /// its derivatives sum over the same rows.
    row_factor: Option<Array1<f64>>,
    hessian: RowCoeffOperator,
    /// The rows and channels of the derivatives, built on the first request so
    /// that a value-only evaluation never builds them (#2940).
    derivatives: OnceLock<(SharedChannels, Vec<F::Row>)>,
}

impl<const K: usize, F: ChannelRowFamily<K>> WiggleHessianWorkspace<K, F> {
    pub(crate) fn new(
        family: F,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        blocks: Vec<Array2<f64>>,
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Self, String> {
        let blocks: Vec<SharedDesign> = blocks.into_iter().map(SharedDesign::new).collect();
        let row_factor =
            subsample.map(|rows| outer_subsample_row_factor(rows, blocks[0].matrix().nrows()));
        let LikelihoodRows { rows, basis } = family.likelihood_rows(block_states, 0)?;
        let hessian = SharedChannels::new(blocks.clone(), basis)
            .hessian::<K, F::Row>(row_factor.as_ref(), |i| Ok(rows[i]))?;
        Ok(Self {
            family,
            block_states: block_states.to_vec(),
            specs: specs.to_vec(),
            blocks,
            row_factor,
            hessian,
            derivatives: OnceLock::new(),
        })
    }

    /// Two concurrent first requests may both build the rows; every operator
    /// reads the ones that were kept, so all share one set of design identities.
    fn derivatives(&self) -> Result<&(SharedChannels, Vec<F::Row>), String> {
        if let Some(built) = self.derivatives.get() {
            return Ok(built);
        }
        let LikelihoodRows { rows, basis } = self.family.likelihood_rows(&self.block_states, 2)?;
        let channels = SharedChannels::new(self.blocks.clone(), basis);
        Ok(self.derivatives.get_or_init(|| (channels, rows)))
    }
}

fn shared(operator: RowCoeffOperator) -> Option<Arc<dyn gam_problem::HyperOperator>> {
    Some(Arc::new(operator))
}

impl<const K: usize, F: ChannelRowFamily<K>> ExactNewtonJointHessianWorkspace
    for WiggleHessianWorkspace<K, F>
{
    /// A family that answers its joint gradient analytically never builds the
    /// working sets that would carry the score of the certified mode to the
    /// constrained posterior, so the workspace hands it over (#2474).
    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        self.family
            .exact_newton_joint_gradient_evaluation(&self.block_states, &self.specs)
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(gam_problem::HyperOperator::to_dense(&self.hessian)))
    }

    fn hessian_matvec_available(&self) -> bool {
        true
    }

    fn hessian_matvec(&self, v: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        if v.len() != self.hessian.dim {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "joint Hessian of dimension {} applied to {} entries",
                    self.hessian.dim,
                    v.len()
                ),
            }
            .into());
        }
        Ok(Some(gam_problem::HyperOperator::mul_vec(&self.hessian, v)))
    }

    /// The curvature source needs a finite diagonal next to the product (#2299).
    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        Ok(Some(self.hessian.diagonal()))
    }

    fn directional_derivative(&self, u: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .directional_derivative_operator(u)?
            .map(|operator| operator.to_dense()))
    }

    fn directional_derivative_operator(
        &self,
        u: &Array1<f64>,
    ) -> Result<Option<Arc<dyn gam_problem::HyperOperator>>, String> {
        Ok(self.directional_derivative_operators(std::slice::from_ref(u))?.remove(0))
    }

    fn directional_derivative_operators(
        &self,
        directions: &[Array1<f64>],
    ) -> Result<Vec<Option<Arc<dyn gam_problem::HyperOperator>>>, String> {
        let (channels, rows) = self.derivatives()?;
        let factor = self.row_factor.as_ref();
        let operators = channels.hessians_along::<K, F::Row>(directions, factor, |i| Ok(rows[i]))?;
        Ok(operators.into_iter().map(shared).collect())
    }

    fn second_directional_derivative(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .second_directional_derivative_operator(u, v)?
            .map(|operator| operator.to_dense()))
    }

    fn second_directional_derivative_operator(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Arc<dyn gam_problem::HyperOperator>>, String> {
        let pair = (u.clone(), v.clone());
        Ok(self.second_directional_derivative_operators(&[pair])?.remove(0))
    }

    fn second_directional_derivative_operators(
        &self,
        pairs: &[(Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<Arc<dyn gam_problem::HyperOperator>>>, String> {
        let (channels, rows) = self.derivatives()?;
        let factor = self.row_factor.as_ref();
        let operators = channels.hessians_along_both::<K, F::Row>(pairs, factor, |i| Ok(rows[i]))?;
        Ok(operators.into_iter().map(shared).collect())
    }

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        let (channels, rows) = self.derivatives()?;
        let traces = channels.second_correction_traces::<K, F::Row>(
            factor,
            second_modes,
            directions,
            pairs,
            self.row_factor.as_ref(),
            |i| Ok(rows[i]),
        )?;
        Ok(Some(traces))
    }
}
