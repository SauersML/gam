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

/// A family whose likelihood row reads the predictors of its first blocks and,
/// where it has one, a monotone wiggle on top of them.
pub(crate) trait ChannelRowFamily<const K: usize>:
    CustomFamily + Clone + Send + Sync + 'static
{
    type Row: ChannelRow<K> + Copy + Send + Sync;

    /// How many blocks bring a design of their own.
    const PREDICTORS: usize;

    /// The rows at `block_states`, deep enough for the Hessian and its
    /// derivatives along up to `directions` coefficient directions.
    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<Self::Row>, String>;
}
