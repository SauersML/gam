//! The latent family as rows of the shared walks over a likelihood ([`Channels`]).
//!
//! The family says where its rows stand and which time designs move their primaries
//! `(q_entry, q_exit, q̇_exit, q_right, μ, ln σ)`. A row adds a [`LatentRow`] to the loss, and the
//! walks turn that into everything the solver asks for.

use super::*;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{Channels, RowLoss};
use crate::gamlss::likelihood_rows::{PointDerivatives, PointRows};
use gam_linalg::pairwise_reduce::pairwise_sum;
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use smallvec::smallvec;

const PRIMARIES: usize = LATENT_SURVIVAL_PRIMARY_DIM;

pub(super) type RowResult<T> = Result<T, LatentSurvivalError>;

/// The seeds of each derivative of a row's log-likelihood that a loss adds up.
pub(super) type LatentTerms = SmallVec<[SmallVec<[LatentSeed; 2]>; 2]>;

/// One row of the loss `−Σ_i w_i Σ_t ∂_t ℓ_i`, where `∂_t` differentiates the log-likelihood along
/// the seeds of term `t`. The one term without a seed gives the negative log-likelihood itself.
pub(super) struct LatentRow {
    /// The weight and the likelihood. A row of weight zero has none and is never looked at.
    likelihood: Option<(f64, OwnedRowPoint)>,
    terms: LatentTerms,
}

/// A [`LatentRowPoint`] that shares the family's kernels instead of borrowing them, so that a loss
/// can outlive the call that built it.
struct OwnedRowPoint {
    kernels: Arc<KernelStore>,
    index: usize,
    row: LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    estimates_sigma: bool,
    outcome: LatentOutcome,
}

impl OwnedRowPoint {
    fn borrowed(&self) -> LatentRowPoint<'_> {
        LatentRowPoint {
            kernels: self.kernels.row(self.index),
            row: self.row,
            point: self.point,
            estimates_sigma: self.estimates_sigma,
            outcome: self.outcome,
        }
    }
}

impl LatentRow {
    /// The row's loss, differentiated along each of `directions`, with its gradient and its Hessian
    /// over the primaries.
    fn along(&self, directions: &[&[f64; PRIMARIES]]) -> RowResult<Order2<PRIMARIES>> {
        let mut loss = Order2::constant(0.0);
        if let Some((weight, likelihood)) = &self.likelihood {
            let likelihood = likelihood.borrowed();
            for term in &self.terms {
                let directions = directions.iter().map(|&&along| LatentSeed::Primaries(along));
                let seeds: SmallVec<[LatentSeed; 3]> =
                    term.iter().copied().chain(directions).collect();
                loss = loss.sub(&likelihood.along(&seeds)?.scale(*weight));
            }
        }
        Ok(loss)
    }
}

impl RowLoss<PRIMARIES> for LatentRow {
    fn gradient(&self) -> Result<[f64; PRIMARIES], String> {
        Ok(self.along(&[])?.into_channels().1)
    }

    fn curvature(
        &self,
        along: &[&[f64; PRIMARIES]],
    ) -> Result<[[f64; PRIMARIES]; PRIMARIES], String> {
        Ok(self.along(along)?.into_channels().2)
    }
}

impl LatentSurvivalFamily {
    /// The time designs of `q_entry`, `q_exit`, `q̇_exit` and `q_right`. No coefficient moves a
    /// primary without one, and whether an event came before the exit depends on the first two alone.
    pub(super) fn time_designs(&self) -> [Option<&Arc<Array2<f64>>>; 4] {
        let sees_times = self.response == LatentResponse::EventTime;
        [
            Some(&self.x_time_entry),
            Some(&self.x_time_exit),
            sees_times.then_some(&self.x_time_derivative_exit),
            sees_times.then_some(&self.x_time_right),
        ]
    }

    /// The rows at `block_states`, by index.
    fn rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> RowResult<impl Fn(usize) -> RowResult<LatentRowPoint<'a>> + Sync> {
        let (q_entry, q_exit, qdot_exit, mu) = self.split_time_eta(block_states)?;
        let q_right = self.time_q_right(block_states)?;
        let sigma = self.latent_sd(block_states)?;
        Ok(move |row: usize| {
            self.row_point(
                row,
                LatentSurvivalPrimaryPoint {
                    q_entry: q_entry[row],
                    q_exit: q_exit[row],
                    qdot_exit: qdot_exit[row],
                    q_right: q_right[row],
                    mu: mu[row],
                    sigma,
                },
            )
        })
    }

    pub(super) fn joint_slices(&self) -> LatentSurvivalJointSlices {
        let time_end = self.x_time_exit.ncols();
        let mean_end = time_end + self.x_mean.ncols();
        LatentSurvivalJointSlices {
            time: 0..time_end,
            mean: time_end..mean_end,
            log_sigma: self.latent_sd_fixed.is_none().then_some(mean_end..mean_end + 1),
        }
    }

    /// The design of every primary.
    fn channels(&self) -> Channels {
        let slices = self.joint_slices();
        let rows = self.weights.len();
        let time = self.time_designs().map(|design| match design {
            Some(design) => SharedDesign::new(design.clone()),
            None => SharedDesign::new(Array2::<f64>::zeros((rows, 0))),
        });
        let time = time.into_iter().map(|design| (slices.time.start, design));
        let mean = (slices.mean.start, SharedDesign::new(&self.x_mean));
        let log_sigma = slices
            .log_sigma
            .map(|range| (range.start, SharedDesign::new(Array2::<f64>::ones((rows, 1)))));
        Channels::reading(time.chain([mean]).chain(log_sigma))
    }

    /// The rows at `block_states` of the loss that adds up the derivatives `terms` names for each. The
    /// weights are validated before any row is read.
    fn loss_rows(
        &self,
        block_states: &[ParameterBlockState],
        terms: impl Fn(usize) -> LatentTerms + Sync,
    ) -> RowResult<Vec<LatentRow>> {
        let weights = ValidatedLikelihoodWeights::new(&self.weights, self.response.name())?;
        let row_at = self.rows_at(block_states)?;
        let owned = |index: usize| -> RowResult<OwnedRowPoint> {
            let LatentRowPoint { row, point, estimates_sigma, outcome, .. } = row_at(index)?;
            let kernels = Arc::clone(&self.kernels);
            Ok(OwnedRowPoint { kernels, index, row, point, estimates_sigma, outcome })
        };
        let row = |row: usize| -> RowResult<LatentRow> {
            let weight = weights.at(row);
            let likelihood = if weight == 0.0 { None } else { Some((weight, owned(row)?)) };
            Ok(LatentRow { likelihood, terms: terms(row) })
        };
        (0..self.weights.len()).into_par_iter().map(row).collect()
    }

    /// That loss in the coefficients.
    pub(super) fn loss(
        &self,
        block_states: &[ParameterBlockState],
        terms: impl Fn(usize) -> LatentTerms + Sync,
    ) -> Result<PointRows<PRIMARIES, LatentRow>, String> {
        Ok(PointRows { channels: self.channels(), rows: self.loss_rows(block_states, terms)? })
    }

    /// The value, the gradient and the Hessian of that loss, from one evaluation of every row.
    pub(super) fn loss_to_second_order(
        &self,
        block_states: &[ParameterBlockState],
        terms: impl Fn(usize) -> LatentTerms + Sync,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let loss = self.loss(block_states, terms)?;
        loss.channels.sums(|row| Ok(loss.rows[row].along(&[])?.into_channels()))
    }

    /// The negative log-likelihood in the coefficients.
    pub(super) fn negative_log_likelihood(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<PointRows<PRIMARIES, LatentRow>, String> {
        self.loss(block_states, |_| smallvec![SmallVec::new()])
    }

    /// The log-likelihood alone. A row's value here and in [`Self::evaluate_exact_newton_joint_dense`]
    /// is the same expression, and both add the rows up in pairs, so the two agree in every bit. The
    /// joint-Newton accept test depends on that: it compares this at a trial point with that at the
    /// base point (#2714).
    pub(super) fn summed_log_likelihood(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<f64, String> {
        self.sum_of(&self.loss_rows(block_states, |_| smallvec![SmallVec::new()])?)
    }

    /// The log-likelihood and its gradient, from one evaluation of every row.
    pub(super) fn log_likelihood_and_gradient(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let loss = self.negative_log_likelihood(block_states)?;
        Ok((self.sum_of(&loss.rows)?, -loss.gradient()?))
    }

    /// The log-likelihood that `rows` add up to.
    fn sum_of(&self, rows: &[LatentRow]) -> Result<f64, String> {
        let value = |row: &LatentRow| -> RowResult<f64> {
            match &row.likelihood {
                Some((weight, likelihood)) => Ok(-(likelihood.borrowed().value()? * weight)),
                None => Ok(0.0),
            }
        };
        let values = rows.par_iter().map(value).collect::<RowResult<Vec<f64>>>()?;
        let log_likelihood = -pairwise_sum(&values);
        if log_likelihood.is_finite() {
            Ok(log_likelihood)
        } else {
            let name = self.response.name();
            Err(format!("{name} log-likelihood is not finite: {log_likelihood}"))
        }
    }

    /// The log-likelihood, its gradient and the observed information.
    pub(super) fn evaluate_exact_newton_joint_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let (loss, gradient, information) =
            self.loss_to_second_order(block_states, |_| smallvec![SmallVec::new()])?;
        Ok((-loss, -gradient, information))
    }

    /// The working sets of the blocks: the block diagonal of
    /// [`Self::evaluate_exact_newton_joint_dense`].
    pub(super) fn evaluate_blocks(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        let (log_likelihood, gradient, hessian) =
            self.evaluate_exact_newton_joint_dense(block_states)?;
        let slices = self.joint_slices();
        let blockworking_sets = [Some(slices.time), Some(slices.mean), slices.log_sigma]
            .into_iter()
            .flatten()
            .map(|range| BlockWorkingSet::ExactNewton {
                gradient: gradient.slice(s![range.clone()]).to_owned(),
                hessian: SymmetricMatrix::Dense(hessian.slice(s![range.clone(), range]).to_owned()),
            })
            .collect();
        Ok(FamilyEvaluation {
            log_likelihood,
            blockworking_sets,
        })
    }

    /// The information of the Jeffreys term, for derivatives along up to `directions` coefficient
    /// directions: the observed one.
    pub(super) fn jeffreys_information(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: usize,
    ) -> Result<Box<dyn PointDerivatives>, String> {
        require_one_spec_per_state("the Jeffreys information", specs, block_states)?;
        if directions > 3 {
            return Err("the row ends at its fifth derivative".to_string());
        }
        Ok(Box::new(self.negative_log_likelihood(block_states)?))
    }
}
