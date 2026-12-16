//! The likelihood rows of a family at one set of block states.

use super::channel_rows::Channels;
use super::*;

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
