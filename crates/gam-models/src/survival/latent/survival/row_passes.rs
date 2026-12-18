//! The latent families as rows of the shared walks over a likelihood ([`Channels`]), written once
//! for the survival and the binary deployment.
//!
//! A deployment says where its rows stand and which time designs move their primaries
//! `(q_entry, q_exit, q̇_exit, q_right, μ, ln σ)` ([`LatentRowFamily`]). A row adds a [`LatentRow`] to
//! the loss, and the walks turn that into everything the solver asks for.

use super::*;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{Channels, RowLoss};
use crate::gamlss::likelihood_rows::PointRows;
use gam_linalg::pairwise_reduce::pairwise_sum;
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use smallvec::smallvec;

const PRIMARIES: usize = LATENT_SURVIVAL_PRIMARY_DIM;

pub(super) type RowResult<T> = Result<T, LatentSurvivalError>;

/// The seeds of each derivative of a row's log-likelihood that a loss adds up.
pub(super) type LatentTerms = SmallVec<[SmallVec<[LatentSeed; 2]>; 2]>;

/// One row of the loss `−Σ_i w_i Σ_t ∂_t ℓ_i`, where `∂_t` differentiates the log-likelihood along
/// the seeds of term `t`. The one term without a seed gives the negative log-likelihood itself.
pub(super) struct LatentRow<'a> {
    /// The weight and the likelihood. A row of weight zero has none and is never looked at.
    likelihood: Option<(f64, LatentRowPoint<'a>)>,
    terms: LatentTerms,
}

impl LatentRow<'_> {
    /// The row's loss, differentiated along each of `directions`, with its gradient and its Hessian
    /// over the primaries.
    fn along(&self, directions: &[&[f64; PRIMARIES]]) -> RowResult<Order2<PRIMARIES>> {
        let mut loss = Order2::constant(0.0);
        if let Some((weight, likelihood)) = &self.likelihood {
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

impl RowLoss<PRIMARIES> for LatentRow<'_> {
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

/// A latent family as its rows.
pub(super) trait LatentRowFamily: Sync {
    /// The deployment's name in refusals.
    const LABEL: &'static str;

    fn row_weights(&self) -> &Array1<f64>;
    fn mean_design(&self) -> &DesignMatrix;
    /// The time designs of `q_entry`, `q_exit`, `q̇_exit` and `q_right`. No coefficient moves a
    /// primary without one.
    fn time_designs(&self) -> [Option<&Arc<Array2<f64>>>; 4];
    /// Whether `ln σ` is a coefficient.
    fn estimates_sigma(&self) -> bool;
    /// The rows at `block_states`, by index.
    fn rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> RowResult<impl Fn(usize) -> RowResult<LatentRowPoint<'a>> + Sync>;

    fn joint_slices(&self) -> LatentSurvivalJointSlices {
        let time_end = self.time_designs().into_iter().flatten().next().map_or(0, |x| x.ncols());
        let mean_end = time_end + self.mean_design().ncols();
        LatentSurvivalJointSlices {
            time: 0..time_end,
            mean: time_end..mean_end,
            log_sigma: self.estimates_sigma().then_some(mean_end..mean_end + 1),
        }
    }

    /// The design of every primary.
    fn channels(&self) -> Channels {
        let slices = self.joint_slices();
        let rows = self.row_weights().len();
        let time = self.time_designs().map(|design| match design {
            Some(design) => SharedDesign::new(design.clone()),
            None => SharedDesign::new(Array2::<f64>::zeros((rows, 0))),
        });
        let time = time.into_iter().map(|design| (slices.time.start, design));
        let mean = (slices.mean.start, SharedDesign::new(self.mean_design()));
        let log_sigma = slices
            .log_sigma
            .map(|range| (range.start, SharedDesign::new(Array2::<f64>::ones((rows, 1)))));
        Channels::reading(time.chain([mean]).chain(log_sigma))
    }

    /// The rows at `block_states` of the loss that adds up the derivatives `terms` names for each. The
    /// weights are validated before any row is read.
    fn loss_rows<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
        terms: impl Fn(usize) -> LatentTerms + Sync,
    ) -> RowResult<Vec<LatentRow<'a>>> {
        let weights =
            ValidatedLikelihoodWeights::new(self.row_weights(), &format!("latent-{}", Self::LABEL))?;
        let row_at = self.rows_at(block_states)?;
        let row = |row: usize| -> RowResult<LatentRow<'a>> {
            let weight = weights.at(row);
            let likelihood = if weight == 0.0 { None } else { Some((weight, row_at(row)?)) };
            Ok(LatentRow { likelihood, terms: terms(row) })
        };
        (0..self.row_weights().len()).into_par_iter().map(row).collect()
    }

    /// That loss in the coefficients.
    fn loss<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
        terms: impl Fn(usize) -> LatentTerms + Sync,
    ) -> Result<PointRows<PRIMARIES, LatentRow<'a>>, String> {
        Ok(PointRows { channels: self.channels(), rows: self.loss_rows(block_states, terms)? })
    }

    /// The value, the gradient and the Hessian of that loss, from one evaluation of every row.
    fn loss_to_second_order(
        &self,
        block_states: &[ParameterBlockState],
        terms: impl Fn(usize) -> LatentTerms + Sync,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let loss = self.loss(block_states, terms)?;
        loss.channels.sums(|row| Ok(loss.rows[row].along(&[])?.into_channels()))
    }

    /// The negative log-likelihood in the coefficients.
    fn negative_log_likelihood<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<PointRows<PRIMARIES, LatentRow<'a>>, String> {
        self.loss(block_states, |_| smallvec![SmallVec::new()])
    }

    /// The log-likelihood alone. A row's value here and in [`Self::evaluate_exact_newton_joint_dense`]
    /// is the same expression, and both add the rows up in pairs, so the two agree in every bit. The
    /// joint-Newton accept test depends on that: it compares this at a trial point with that at the
    /// base point (#2714).
    fn summed_log_likelihood(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        self.sum_of(&self.loss_rows(block_states, |_| smallvec![SmallVec::new()])?)
    }

    /// The log-likelihood and its gradient, from one evaluation of every row.
    fn log_likelihood_and_gradient(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let loss = self.negative_log_likelihood(block_states)?;
        Ok((self.sum_of(&loss.rows)?, -loss.gradient()?))
    }

    /// The log-likelihood that `rows` add up to.
    fn sum_of(&self, rows: &[LatentRow<'_>]) -> Result<f64, String> {
        let value = |row: &LatentRow<'_>| -> RowResult<f64> {
            match &row.likelihood {
                Some((weight, likelihood)) => Ok(-(likelihood.value()? * weight)),
                None => Ok(0.0),
            }
        };
        let values = rows.par_iter().map(value).collect::<RowResult<Vec<f64>>>()?;
        let log_likelihood = -pairwise_sum(&values);
        if log_likelihood.is_finite() {
            Ok(log_likelihood)
        } else {
            Err(format!("latent {} log-likelihood is not finite: {log_likelihood}", Self::LABEL))
        }
    }

    /// The log-likelihood, its gradient and the observed information.
    fn evaluate_exact_newton_joint_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let (loss, gradient, information) =
            self.loss_to_second_order(block_states, |_| smallvec![SmallVec::new()])?;
        Ok((-loss, -gradient, information))
    }

    /// The working sets of the blocks: the block diagonal of
    /// [`Self::evaluate_exact_newton_joint_dense`].
    fn evaluate_blocks(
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
    fn jeffreys_information<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: usize,
    ) -> Result<PointRows<PRIMARIES, LatentRow<'a>>, String> {
        require_one_spec_per_state("the Jeffreys information", specs, block_states)?;
        if directions > 3 {
            return Err("the row ends at its fifth derivative".to_string());
        }
        self.negative_log_likelihood(block_states)
    }
}

impl LatentRowFamily for LatentSurvivalFamily {
    const LABEL: &'static str = "survival";

    fn row_weights(&self) -> &Array1<f64> {
        &self.weights
    }

    fn mean_design(&self) -> &DesignMatrix {
        &self.x_mean
    }

    fn time_designs(&self) -> [Option<&Arc<Array2<f64>>>; 4] {
        [
            Some(&self.x_time_entry),
            Some(&self.x_time_exit),
            Some(&self.x_time_derivative_exit),
            Some(&self.x_time_right),
        ]
    }

    fn estimates_sigma(&self) -> bool {
        self.latent_sd_fixed.is_none()
    }

    fn rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> RowResult<impl Fn(usize) -> RowResult<LatentRowPoint<'a>> + Sync> {
        let (q_entry, q_exit, qdot_exit, mu) = self.split_time_eta(block_states)?;
        let q_right = self.time_q_right(block_states)?;
        let sigma = self.latent_sd(block_states)?;
        Ok(move |row_idx: usize| {
            let point = LatentSurvivalPrimaryPoint {
                q_entry: q_entry[row_idx],
                q_exit: q_exit[row_idx],
                qdot_exit: qdot_exit[row_idx],
                q_right: q_right[row_idx],
                mu: mu[row_idx],
                sigma,
            };
            Ok(LatentRowPoint {
                kernels: self.kernels.row(row_idx),
                row: self.build_row_at(
                    row_idx,
                    point.q_entry,
                    point.q_exit,
                    point.qdot_exit,
                    point.q_right,
                )?,
                point,
                estimates_sigma: self.estimates_sigma(),
                outcome: LatentOutcome::Survival,
            })
        })
    }
}

/// The binary deployment reads the survival row at `q̇_exit = 1` as right-censored: an event is
/// `ln(1 − e^s)` and a non-event `s` of the row's log-survival `s`. It holds σ fixed and has no
/// interval bound, so only the entry and the exit design move a row.
impl LatentRowFamily for LatentBinaryFamily {
    const LABEL: &'static str = "binary";

    fn row_weights(&self) -> &Array1<f64> {
        &self.weights
    }

    fn mean_design(&self) -> &DesignMatrix {
        &self.x_mean
    }

    fn time_designs(&self) -> [Option<&Arc<Array2<f64>>>; 4] {
        [Some(&self.x_time_entry), Some(&self.x_time_exit), None, None]
    }

    fn estimates_sigma(&self) -> bool {
        false
    }

    fn rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> RowResult<impl Fn(usize) -> RowResult<LatentRowPoint<'a>> + Sync> {
        let (q_entry, q_exit, mu) = self.split_time_eta(block_states)?;
        Ok(move |row_idx: usize| {
            let point = LatentSurvivalPrimaryPoint {
                q_entry: q_entry[row_idx],
                q_exit: q_exit[row_idx],
                qdot_exit: 1.0,
                q_right: q_exit[row_idx],
                mu: mu[row_idx],
                sigma: self.latent_sd,
            };
            Ok(LatentRowPoint {
                kernels: self.kernels.row(row_idx),
                row: self.build_right_censored_row_at(row_idx, point.q_entry, point.q_exit)?,
                point,
                estimates_sigma: false,
                outcome: LatentOutcome::of_binary(self.event_target[row_idx])?,
            })
        })
    }
}
