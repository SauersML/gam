//! The joint value, score and information of both latent window families, with their
//! coefficient and baseline-chart derivatives.
//!
//! A row reads its coefficients only through the six primaries
//! `(q_entry, q_exit, q̇_exit, q_right, μ, log σ)`, each linear in them. With `X_i` the row's
//! primary Jacobian, every joint quantity is a weighted sum of `X_iᵀ g_i` and `X_iᵀ F_i X_i`,
//! where the row kernels `g_i` and `F_i` come from one [`LatentRowKernel`] and the sums from
//! one [`LatentWindowFamily`] method, whichever family the row belongs to.
//!
//! A baseline-chart coordinate moves only the four time offsets, so its axis is a primary
//! direction `d_i = ∂q_i/∂θ`, one more seed of the same row jet. The background scale `ln m` of
//! a loaded/unloaded chart moves no offset; it is read through `φ_i = ∂ℓ_i/∂ln m` (#2714).

use super::*;
use crate::survival::construction::LatentSurvivalOffsetGeometry;

/// Rows whose primary lifts, up to 2 KB each, are held at a time.
pub(super) const LIFT_BLOCK_ROWS: usize = 8192;

/// What a row observes of its log survival.
#[derive(Clone, Copy)]
pub(super) enum LatentRowOutcome {
    /// The row's own censored or exact-event likelihood.
    Survival { include_log_sigma: bool },
    /// The binary deployment: `ℓ = s` for a survivor and `ℓ = log(1 − eˢ)` for an event.
    Binary { event: u8 },
}

/// One row's likelihood at one point, read as derivative channels over the row primaries.
pub(super) struct LatentRowKernel<'a> {
    pub(super) quadctx: &'a QuadratureContext,
    pub(super) row: LatentSurvivalRow,
    pub(super) point: LatentSurvivalPrimaryPoint,
    pub(super) outcome: LatentRowOutcome,
}

/// `(value, gradient, matrix)` over the row primaries.
type PrimaryTerms = (f64, Array1<f64>, Array2<f64>);

impl LatentRowKernel<'_> {
    fn log_likelihood(&self) -> Result<f64, LatentSurvivalError> {
        let Self { quadctx, row, point, .. } = self;
        match self.outcome {
            LatentRowOutcome::Survival { include_log_sigma } => {
                latent_survival_row_primary_value(quadctx, row, *point, include_log_sigma)
            }
            LatentRowOutcome::Binary { event } => binary_log_likelihood_from_log_survival(
                latent_survival_row_primary_value(quadctx, row, *point, false)?,
                event,
            ),
        }
    }

    /// `(ℓ, ∇ℓ, −∇²ℓ)`.
    fn order_two(&self) -> Result<PrimaryTerms, LatentSurvivalError> {
        let Self { quadctx, row, point, .. } = self;
        match self.outcome {
            LatentRowOutcome::Survival { include_log_sigma } => {
                latent_survival_row_primary_gradient_hessian(quadctx, row, *point, include_log_sigma)
            }
            LatentRowOutcome::Binary { event } => {
                let (log_survival, gradient, information) =
                    latent_survival_row_primary_gradient_hessian(quadctx, row, *point, false)?;
                let binary = binary_from_log_survival(log_survival, event)?;
                let mut information = binary.grad_scale * information;
                for ((a, b), entry) in information.indexed_iter_mut() {
                    *entry += binary.outer_scale * gradient[a] * gradient[b];
                }
                Ok((binary.log_lik, binary.grad_scale * gradient, information))
            }
        }
    }

    /// `(∇ℓ, −∇²ℓ, −∇³ℓ[u])`.
    fn one_seed(
        &self,
        u: &Array1<f64>,
    ) -> Result<(Array1<f64>, Array2<f64>, Array2<f64>), LatentSurvivalError> {
        let Self { quadctx, row, point, .. } = self;
        match self.outcome {
            LatentRowOutcome::Survival { include_log_sigma } => {
                latent_survival_row_primary_one_seed_channels(quadctx, row, *point, u, include_log_sigma)
            }
            LatentRowOutcome::Binary { event } => {
                latent_binary_row_one_seed_channels(quadctx, row, *point, event, u)
            }
        }
    }

    /// `−∇³ℓ[u]`.
    pub(super) fn third(&self, u: &Array1<f64>) -> Result<Array2<f64>, LatentSurvivalError> {
        let Self { quadctx, row, point, .. } = self;
        match self.outcome {
            LatentRowOutcome::Survival { include_log_sigma } => {
                latent_survival_row_primary_third_contracted(quadctx, row, *point, u, include_log_sigma)
            }
            LatentRowOutcome::Binary { event } => {
                Ok(latent_binary_row_one_seed_channels(quadctx, row, *point, event, u)?.2)
            }
        }
    }

    /// `−∇⁴ℓ[u, v]`.
    pub(super) fn fourth(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, LatentSurvivalError> {
        let Self { quadctx, row, point, .. } = self;
        match self.outcome {
            LatentRowOutcome::Survival { include_log_sigma } => {
                latent_survival_row_primary_fourth_contracted(quadctx, row, *point, u, v, include_log_sigma)
            }
            LatentRowOutcome::Binary { event } => {
                latent_binary_row_contracted_fourth(quadctx, row, *point, event, u, v)
            }
        }
    }

    /// `−∇⁵ℓ[u, v, w]`.
    pub(super) fn fifth(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
        w: &Array1<f64>,
    ) -> Result<Array2<f64>, LatentSurvivalError> {
        let Self { quadctx, row, point, .. } = self;
        match self.outcome {
            LatentRowOutcome::Survival { include_log_sigma } => {
                latent_survival_row_primary_fifth_contracted(quadctx, row, *point, u, v, w, include_log_sigma)
            }
            LatentRowOutcome::Binary { event } => {
                latent_binary_row_contracted_fifth(quadctx, row, *point, event, u, v, w)
            }
        }
    }

    fn reads_log_sigma(&self) -> bool {
        matches!(self.outcome, LatentRowOutcome::Survival { include_log_sigma: true })
    }

    /// `φ = ∂ℓ/∂ln m`, or `∂φ/∂ln m` at order `Second`, as a jet over the first `K` primaries.
    fn background_jet<const K: usize, B: LatentPrimaryJetBackend<K, Jet: JetScalar<K>>>(
        &self,
        backend: &B,
        order: LatentBackgroundScaleOrder,
    ) -> Result<B::Jet, LatentSurvivalError> {
        let Self { quadctx, row, point, .. } = self;
        match self.outcome {
            LatentRowOutcome::Survival { .. } => {
                latent_survival_row_background_scale_jet(backend, quadctx, row, *point, order)
            }
            LatentRowOutcome::Binary { event } => {
                latent_binary_row_background_scale_jet(backend, quadctx, row, *point, event, order)
            }
        }
    }

    /// `(−φ, −∇φ, −∇²φ)` of the background derivative of order `order`.
    fn background(
        &self,
        order: LatentBackgroundScaleOrder,
    ) -> Result<PrimaryTerms, LatentSurvivalError> {
        at_primary_width!(self.reads_log_sigma(), K => {
            let jet = self.background_jet::<K, _>(&LatentOrder2Backend, order)?;
            Ok((-jet.value(), padded_vector(jet.g(), -1.0), padded_matrix(jet.h(), -1.0)))
        })
    }

    /// `−∇³φ[u]` of the background derivative of order `order`.
    fn background_third(
        &self,
        u: &Array1<f64>,
        order: LatentBackgroundScaleOrder,
    ) -> Result<Array2<f64>, LatentSurvivalError> {
        at_primary_width!(self.reads_log_sigma(), K => {
            let backend = LatentOneSeedBackend::<K> { direction: std::array::from_fn(|a| u[a]) };
            let jet = self.background_jet::<K, _>(&backend, order)?;
            Ok(padded_matrix(&jet.contracted_third(), -1.0))
        })
    }

    /// `−∇⁴φ[u, v]` of `φ = ∂ℓ/∂ln m`.
    fn background_fourth(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, LatentSurvivalError> {
        at_primary_width!(self.reads_log_sigma(), K => {
            let backend = LatentTwoSeedBackend::<K> {
                direction_u: std::array::from_fn(|a| u[a]),
                direction_v: std::array::from_fn(|a| v[a]),
            };
            let jet = self.background_jet::<K, _>(&backend, LatentBackgroundScaleOrder::First)?;
            Ok(padded_matrix(&jet.contracted_fourth(), -1.0))
        })
    }
}

/// Row sums of a value, a score and an information matrix.
struct JointTerms {
    value: CompensatedRowSum,
    score: Array1<f64>,
    information: Array2<f64>,
}

impl JointTerms {
    fn merge(&mut self, other: Self) {
        self.value.add(other.value.value());
        self.score += &other.score;
        self.information += &other.information;
    }
}

/// Which row quantity a pair of baseline-chart axes reads.
#[derive(Clone, Copy)]
pub(super) enum ChartPair {
    /// `(ln m, ln m)`.
    Background,
    /// `ln m` with one axis that moves offsets.
    Mixed { loaded: usize },
    /// Two axes that move offsets.
    Loaded { a: usize, b: usize },
}

fn is_background_axis(chart: &LatentSurvivalOffsetGeometry, axis: usize) -> bool {
    chart.unloaded.as_ref().is_some_and(|unloaded| unloaded.axis == axis)
}

pub(super) fn primary_axis(primary: usize) -> Array1<f64> {
    let mut unit = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
    unit[primary] = 1.0;
    unit
}

/// A family whose rows read a latent-frailty survival window: a time block, a mean block and,
/// where it is estimated, a log-σ block.
pub(super) trait LatentWindowFamily: Sync {
    /// Names the family in refusals.
    const LABEL: &'static str;
    /// How many of the four time primaries the coefficients move, counted from `q_entry`.
    const MOVING_TIMES: usize;

    fn likelihood_weights(&self) -> &Array1<f64>;
    /// The design of time primary `primary < MOVING_TIMES`.
    fn time_design(&self, primary: usize) -> &Array2<f64>;
    fn mean_design(&self) -> &DesignMatrix;
    fn estimates_log_sigma(&self) -> bool;
    fn chart(&self) -> Option<&Arc<LatentSurvivalOffsetGeometry>>;
    /// The row kernels at `block_states`.
    fn row_kernels<'a>(
        &'a self,
        block_states: &[ParameterBlockState],
    ) -> Result<impl Fn(usize) -> Result<LatentRowKernel<'a>, LatentSurvivalError> + Sync, String>;

    fn joint_slices(&self) -> LatentSurvivalJointSlices {
        let p_time = self.time_design(LATENT_SURVIVAL_PRIMARY_Q_EXIT).ncols();
        let mean = p_time..p_time + self.mean_design().ncols();
        let log_sigma = self.estimates_log_sigma().then_some(mean.end..mean.end + 1);
        LatentSurvivalJointSlices {
            total: log_sigma.as_ref().map_or(mean.end, |range| range.end),
            time: 0..p_time,
            mean,
            log_sigma,
        }
    }

    /// The joint layout, once every direction is known to have one entry per coefficient.
    fn slices_for(&self, directions: &[&Array1<f64>]) -> Result<LatentSurvivalJointSlices, String> {
        let slices = self.joint_slices();
        match directions.iter().find(|direction| direction.len() != slices.total) {
            Some(direction) => Err(format!(
                "{} coefficient direction has {} entries for {} joint coefficients",
                Self::LABEL,
                direction.len(),
                slices.total
            )),
            None => Ok(slices),
        }
    }

    /// `X_i v`.
    fn row_primary_direction_from_flat(
        &self,
        row: usize,
        slices: &LatentSurvivalJointSlices,
        v: &Array1<f64>,
    ) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
        let v_time = v.slice(s![slices.time.clone()]);
        for primary in 0..Self::MOVING_TIMES {
            out[primary] = self.time_design(primary).row(row).dot(&v_time);
        }
        out[LATENT_SURVIVAL_PRIMARY_MU] =
            self.mean_design().dot_row_view(row, v.slice(s![slices.mean.clone()]));
        if let Some(range) = &slices.log_sigma {
            out[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA] = v[range.start];
        }
        out
    }

    /// `target += w X_iᵀ g`.
    fn add_primary_gradient(
        &self,
        target: &mut Array1<f64>,
        row: usize,
        slices: &LatentSurvivalJointSlices,
        gradient: &Array1<f64>,
        weight: f64,
        quantity: &str,
    ) -> Result<(), String> {
        for primary in 0..Self::MOVING_TIMES {
            let scale = checked_weighted_row_value(weight, gradient[primary], row, quantity)?;
            if scale == 0.0 {
                continue;
            }
            for (i, &x) in self.time_design(primary).row(row).iter().enumerate() {
                if x != 0.0 {
                    target[slices.time.start + i] += scale * x;
                }
            }
        }
        let mean_scale =
            checked_weighted_row_value(weight, gradient[LATENT_SURVIVAL_PRIMARY_MU], row, quantity)?;
        if mean_scale != 0.0 {
            self.mean_design()
                .axpy_row_into(row, mean_scale, &mut target.slice_mut(s![slices.mean.clone()]))
                .map_err(|error| format!("{} mean design row {row}: {error}", Self::LABEL))?;
        }
        if let Some(log_sigma) = &slices.log_sigma {
            target[log_sigma.start] += checked_weighted_row_value(
                weight,
                gradient[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA],
                row,
                quantity,
            )?;
        }
        Ok(())
    }

    /// `target += X_iᵀ F X_i`, reading `F[a, b]` only for `a ≤ b`.
    fn add_primary_information(
        &self,
        target: &mut Array2<f64>,
        row: usize,
        slices: &LatentSurvivalJointSlices,
        kernel: &Array2<f64>,
    ) -> Result<(), String> {
        let time = |primary: usize| self.time_design(primary).row(row);
        {
            let block = &mut target.slice_mut(s![slices.time.clone(), slices.time.clone()]);
            for a in 0..Self::MOVING_TIMES {
                dense_outer_accumulate(block, kernel[[a, a]], time(a));
            }
            for b in 1..Self::MOVING_TIMES {
                for a in 0..b {
                    if kernel[[a, b]] != 0.0 {
                        dense_symmetric_cross_accumulate(block, kernel[[a, b]], time(a), time(b));
                    }
                }
            }
        }
        let unavailable = |error: String| format!("{} mean design row {row}: {error}", Self::LABEL);
        self.mean_design()
            .syr_row_into_view(
                row,
                kernel[[LATENT_SURVIVAL_PRIMARY_MU, LATENT_SURVIVAL_PRIMARY_MU]],
                target.slice_mut(s![slices.mean.clone(), slices.mean.clone()]),
            )
            .map_err(|error| unavailable(error.to_string()))?;
        let mean_row = self
            .mean_design()
            .try_row_chunk(row..row + 1)
            .map_err(|error| unavailable(error.to_string()))?;
        let mean = mean_row.row(0);
        let nonzero = |x: ArrayView1<'_, f64>| -> SmallVec<[(usize, f64); 16]> {
            x.iter().copied().enumerate().filter(|&(_, value)| value != 0.0).collect()
        };
        let mean_entries = nonzero(mean);
        for a in 0..Self::MOVING_TIMES {
            let weight = kernel[[a, LATENT_SURVIVAL_PRIMARY_MU]];
            if weight == 0.0 {
                continue;
            }
            for (i, xi) in nonzero(time(a)) {
                for &(j, xj) in &mean_entries {
                    target[[slices.time.start + i, slices.mean.start + j]] += weight * xi * xj;
                    target[[slices.mean.start + j, slices.time.start + i]] += weight * xj * xi;
                }
            }
        }
        let Some(log_sigma) = &slices.log_sigma else {
            return Ok(());
        };
        let sigma = log_sigma.start;
        target[[sigma, sigma]] +=
            kernel[[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, LATENT_SURVIVAL_PRIMARY_LOG_SIGMA]];
        let times = (0..Self::MOVING_TIMES).map(|a| (a, slices.time.start, nonzero(time(a))));
        let mean_block = (LATENT_SURVIVAL_PRIMARY_MU, slices.mean.start, mean_entries);
        for (primary, start, entries) in times.chain(std::iter::once(mean_block)) {
            let weight = kernel[[primary, LATENT_SURVIVAL_PRIMARY_LOG_SIGMA]];
            if weight == 0.0 {
                continue;
            }
            for (i, x) in entries {
                target[[start + i, sigma]] += weight * x;
                target[[sigma, start + i]] += weight * x;
            }
        }
        Ok(())
    }

    /// Fold the rows of positive weight, in fixed chunks reduced in order.
    fn reduce_rows<A: Send>(
        &self,
        block_states: &[ParameterBlockState],
        init: impl Fn() -> A + Sync,
        add_row: impl Fn(usize, f64, &LatentRowKernel<'_>, &mut A) -> Result<(), String> + Sync,
        combine: impl FnMut(&mut A, A),
    ) -> Result<A, String> {
        let weights = ValidatedLikelihoodWeights::new(self.likelihood_weights(), Self::LABEL)?;
        let kernels = self.row_kernels(block_states)?;
        deterministic_latent_survival_row_reduction(
            self.likelihood_weights().len(),
            init,
            |row, acc| {
                let weight = weights.at(row);
                if weight == 0.0 {
                    return Ok(());
                }
                add_row(row, weight, &kernels(row)?, acc)
            },
            combine,
        )
    }

    /// `(Σ w v_i, Σ w X_iᵀ g_i, Σ w X_iᵀ F_i X_i)` over the row terms `(v, g, F)`.
    fn assemble_terms(
        &self,
        block_states: &[ParameterBlockState],
        quantity: &str,
        terms: impl Fn(usize, &LatentRowKernel<'_>) -> Result<PrimaryTerms, LatentSurvivalError> + Sync,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let slices = self.joint_slices();
        let total = slices.total;
        let sums = self.reduce_rows(
            block_states,
            || JointTerms {
                value: CompensatedRowSum::default(),
                score: Array1::zeros(total),
                information: Array2::zeros((total, total)),
            },
            |row, weight, kernel, acc| {
                let (value, gradient, information) = terms(row, kernel)?;
                acc.value.add(checked_weighted_row_value(weight, value, row, quantity)?);
                self.add_primary_gradient(&mut acc.score, row, &slices, &gradient, weight, quantity)?;
                let weighted = checked_weighted_row_matrix(weight, &information, row, quantity)?;
                self.add_primary_information(&mut acc.information, row, &slices, &weighted)
            },
            JointTerms::merge,
        )?;
        let value = require_finite_likelihood_scalar(sums.value.value(), quantity)?;
        require_finite_likelihood_vector(&sums.score, quantity)?;
        require_finite_likelihood_matrix(&sums.information, quantity)?;
        Ok((value, sums.score, sums.information))
    }

    /// `Σ w X_iᵀ F_i X_i` over the row kernels `F_i`.
    fn assemble_information(
        &self,
        block_states: &[ParameterBlockState],
        quantity: &str,
        information: impl Fn(usize, &LatentRowKernel<'_>) -> Result<Array2<f64>, String> + Sync,
    ) -> Result<Array2<f64>, String> {
        let slices = self.joint_slices();
        let sum = self.reduce_rows(
            block_states,
            || Array2::<f64>::zeros((slices.total, slices.total)),
            |row, weight, kernel, acc| {
                let weighted =
                    checked_weighted_row_matrix(weight, &information(row, kernel)?, row, quantity)?;
                self.add_primary_information(acc, row, &slices, &weighted)
            },
            |total, chunk| *total += &chunk,
        )?;
        require_finite_likelihood_matrix(&sum, quantity)?;
        Ok(sum)
    }

    fn joint_log_likelihood(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        let sum = self.reduce_rows(
            block_states,
            CompensatedRowSum::default,
            |row, weight, kernel, acc| {
                let value = kernel.log_likelihood()?;
                acc.add(checked_weighted_row_value(weight, value, row, "log likelihood")?);
                Ok(())
            },
            |total, chunk| total.add(chunk.value()),
        )?;
        require_finite_likelihood_scalar(sum.value(), "log likelihood")
    }

    /// `(ℓ, ∇ℓ)`. Its `ℓ` is bit-identical to [`Self::joint_log_likelihood`]'s, which the
    /// trust ratio of a joint-Newton step needs (#2714).
    fn evaluate_exact_newton_joint_gradient_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let slices = self.joint_slices();
        let (value, gradient) = self.reduce_rows(
            block_states,
            || (CompensatedRowSum::default(), Array1::<f64>::zeros(slices.total)),
            |row, weight, kernel, (value, gradient)| {
                let (row_value, row_gradient, _) = kernel.order_two()?;
                value.add(checked_weighted_row_value(weight, row_value, row, "log likelihood")?);
                self.add_primary_gradient(gradient, row, &slices, &row_gradient, weight, "gradient")
            },
            |total, chunk| {
                total.0.add(chunk.0.value());
                total.1 += &chunk.1;
            },
        )?;
        let value = require_finite_likelihood_scalar(value.value(), "log likelihood")?;
        require_finite_likelihood_vector(&gradient, "gradient")?;
        Ok((value, gradient))
    }

    /// `(ℓ, ∇ℓ, −∇²ℓ)`.
    fn evaluate_exact_newton_joint_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        self.assemble_terms(block_states, "likelihood", |_, kernel| kernel.order_two())
    }

    /// `H v`.
    fn joint_hessian_matvec(
        &self,
        block_states: &[ParameterBlockState],
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        let slices = self.slices_for(&[v])?;
        let product = self.reduce_rows(
            block_states,
            || Array1::<f64>::zeros(slices.total),
            |row, weight, kernel, acc| {
                let direction = self.row_primary_direction_from_flat(row, &slices, v);
                let moved = kernel.order_two()?.2.dot(&direction);
                self.add_primary_gradient(acc, row, &slices, &moved, weight, "Hessian matvec")
            },
            |total, chunk| *total += &chunk,
        )?;
        require_finite_likelihood_vector(&product, "Hessian matvec")?;
        Ok(product)
    }

    /// `D_βH[v]`.
    fn exact_newton_joint_hessian_directional_derivative_dense(
        &self,
        block_states: &[ParameterBlockState],
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = self.slices_for(&[v])?;
        self.assemble_information(block_states, "contracted third", |row, kernel| {
            Ok(kernel.third(&self.row_primary_direction_from_flat(row, &slices, v))?)
        })
    }

    /// `D²_βH[u, v]`.
    fn exact_newton_joint_hessian_second_directional_derivative_dense(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = self.slices_for(&[u, v])?;
        self.assemble_information(block_states, "contracted fourth", |row, kernel| {
            Ok(kernel.fourth(
                &self.row_primary_direction_from_flat(row, &slices, u),
                &self.row_primary_direction_from_flat(row, &slices, v),
            )?)
        })
    }

    /// Every canonical axis `e_a` of an information derivative whose row kernel is linear in
    /// one primary seed, from one lift per row along each primary `e_γ` its design touches:
    ///
    /// ```text
    ///   D[e_a]_i = X_iᵀ (Σ_γ (X_i e_a)_γ F_{i,γ}) X_i
    /// ```
    ///
    /// A pass per axis would rebuild every row's jet `p` times (#2714). The lifts of one block of
    /// rows are held at a time and the axes reduced one by one, so no chunk holds a `p³`
    /// accumulator.
    fn joint_hessian_axes_from_primary_lifts(
        &self,
        block_states: &[ParameterBlockState],
        quantity: &str,
        lift: impl Fn(usize, &LatentRowKernel<'_>, &Array1<f64>) -> Result<Array2<f64>, String> + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};

        let weights = ValidatedLikelihoodWeights::new(self.likelihood_weights(), Self::LABEL)?;
        let kernels = self.row_kernels(block_states)?;
        let slices = self.joint_slices();
        let total = slices.total;
        let n = self.likelihood_weights().len();
        let touches = |row: usize, primary: usize| match primary {
            LATENT_SURVIVAL_PRIMARY_MU => !slices.mean.is_empty(),
            LATENT_SURVIVAL_PRIMARY_LOG_SIGMA => slices.log_sigma.is_some(),
            time => {
                time < Self::MOVING_TIMES
                    && self.time_design(time).row(row).iter().any(|&value| value != 0.0)
            }
        };
        let mut axes = vec![Array2::<f64>::zeros((total, total)); total];
        for start in (0..n).step_by(LIFT_BLOCK_ROWS) {
            let end = n.min(start + LIFT_BLOCK_ROWS);
            let row_lifts: Vec<Vec<(usize, Array2<f64>)>> = (start..end)
                .into_par_iter()
                .map(|row| -> Result<Vec<(usize, Array2<f64>)>, String> {
                    if weights.at(row) == 0.0 {
                        return Ok(Vec::new());
                    }
                    let kernel = kernels(row)?;
                    (0..LATENT_SURVIVAL_PRIMARY_DIM)
                        .filter(|&primary| touches(row, primary))
                        .map(|primary| {
                            lift(row, &kernel, &primary_axis(primary))
                                .map(|lifted| (primary, lifted))
                        })
                        .collect()
                })
                .collect::<Result<_, String>>()?;
            for (axis, sum) in axes.iter_mut().enumerate() {
                let mut unit = Array1::<f64>::zeros(total);
                unit[axis] = 1.0;
                *sum += &deterministic_latent_survival_row_reduction(
                    end - start,
                    || Array2::<f64>::zeros((total, total)),
                    |offset, acc| {
                        if row_lifts[offset].is_empty() {
                            return Ok(());
                        }
                        let row = start + offset;
                        let direction = self.row_primary_direction_from_flat(row, &slices, &unit);
                        let mut combined = Array2::<f64>::zeros((
                            LATENT_SURVIVAL_PRIMARY_DIM,
                            LATENT_SURVIVAL_PRIMARY_DIM,
                        ));
                        for (primary, kernel) in &row_lifts[offset] {
                            if direction[*primary] != 0.0 {
                                combined.scaled_add(direction[*primary], kernel);
                            }
                        }
                        let weighted =
                            checked_weighted_row_matrix(weights.at(row), &combined, row, quantity)?;
                        self.add_primary_information(acc, row, &slices, &weighted)
                    },
                    |total, chunk| *total += &chunk,
                )?;
            }
        }
        for sum in &axes {
            require_finite_likelihood_matrix(sum, quantity)?;
        }
        Ok(axes)
    }

    /// `{D_βH[e_a]}` over every coefficient axis.
    fn exact_newton_joint_hessian_directional_derivative_all_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Vec<Array2<f64>>, String> {
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "contracted third",
            |_, kernel, primary| Ok(kernel.third(primary)?),
        )
    }

    /// `{D³_βH[u, v, e_a]}` over every coefficient axis (#2677).
    fn exact_newton_joint_hessian_third_directional_derivative_all_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let slices = self.slices_for(&[u, v])?;
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "contracted fifth",
            |row, kernel, primary| {
                Ok(kernel.fifth(
                    &self.row_primary_direction_from_flat(row, &slices, u),
                    &self.row_primary_direction_from_flat(row, &slices, v),
                    primary,
                )?)
            },
        )
    }

    /// `∇²_β tr(W · H(β))` for a symmetric trace weight `W`, in one row pass (#2714):
    ///
    /// ```text
    ///   Σ_i w_i X_iᵀ M_i X_i,   M_i = Σ_γδ (X_i W X_iᵀ)[γ, δ] · F_i(e_γ, e_δ),
    /// ```
    ///
    /// with `F_i(u, v) = −∇⁴ℓ_i[u, v]`, symmetric in its seeds: at most 21 row jets per row,
    /// against `p(p+1)/2` passes over the data. `W` is never factorized, so it may be signed.
    fn jeffreys_information_contracted_trace_hessian_dense(
        &self,
        block_states: &[ParameterBlockState],
        weight: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = self.joint_slices();
        let total = slices.total;
        if weight.dim() != (total, total) {
            return Err(format!(
                "{} trace weight is {:?} for {total} joint coefficients",
                Self::LABEL,
                weight.dim()
            ));
        }
        let live = if slices.log_sigma.is_some() {
            LATENT_SURVIVAL_PRIMARY_DIM
        } else {
            LATENT_SURVIVAL_PRIMARY_LOG_SIGMA
        };
        let quantity = "contracted trace fourth";
        self.assemble_information(block_states, quantity, |row, kernel| {
            let mut primary_weight = Array2::<f64>::zeros((live, live));
            for delta in 0..live {
                let mut x_delta = Array1::<f64>::zeros(total);
                self.add_primary_gradient(
                    &mut x_delta,
                    row,
                    &slices,
                    &primary_axis(delta),
                    1.0,
                    quantity,
                )?;
                let column =
                    self.row_primary_direction_from_flat(row, &slices, &weight.dot(&x_delta));
                for gamma in 0..live {
                    primary_weight[[gamma, delta]] = column[gamma];
                }
            }
            let mut contracted =
                Array2::<f64>::zeros((LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM));
            for gamma in 0..live {
                for delta in gamma..live {
                    let pair = if gamma == delta {
                        primary_weight[[gamma, gamma]]
                    } else {
                        primary_weight[[gamma, delta]] + primary_weight[[delta, gamma]]
                    };
                    if pair != 0.0 {
                        let fourth = kernel.fourth(&primary_axis(gamma), &primary_axis(delta))?;
                        contracted.scaled_add(pair, &fourth);
                    }
                }
            }
            Ok(contracted)
        })
    }

    /// The chart axis a hyper coordinate addresses (#2714).
    fn baseline_theta_family_axis(
        &self,
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<(Arc<LatentSurvivalOffsetGeometry>, usize), String> {
        latent_baseline_theta_family_axis(self.chart(), hyper_layout, psi_index)
    }

    /// The offset direction `∂q_i/∂θ_axis`.
    fn chart_direction(
        &self,
        chart: &LatentSurvivalOffsetGeometry,
        row: usize,
        axis: usize,
    ) -> Array1<f64> {
        let partials = [
            &chart.offset_entry_theta,
            &chart.offset_exit_theta,
            &chart.derivative_offset_exit_theta,
            &chart.offset_right_theta,
        ];
        let mut direction = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
        for (primary, partial) in partials.iter().take(Self::MOVING_TIMES).enumerate() {
            direction[primary] = partial[[row, axis]];
        }
        direction
    }

    /// The offset direction `∂²q_i/∂θ_a∂θ_b`.
    fn chart_second_direction(
        &self,
        chart: &LatentSurvivalOffsetGeometry,
        row: usize,
        a: usize,
        b: usize,
    ) -> Array1<f64> {
        let partials = [
            &chart.offset_entry_theta_theta,
            &chart.offset_exit_theta_theta,
            &chart.derivative_offset_exit_theta_theta,
            &chart.offset_right_theta_theta,
        ];
        let mut direction = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
        for (primary, partial) in partials.iter().take(Self::MOVING_TIMES).enumerate() {
            direction[primary] = partial[[row, a, b]];
        }
        direction
    }

    fn require_chart_axis(
        &self,
        chart: &LatentSurvivalOffsetGeometry,
        axis: usize,
    ) -> Result<(), String> {
        let n = self.likelihood_weights().len();
        if axis < chart.theta.len() && chart.offset_exit_theta.nrows() == n {
            return Ok(());
        }
        Err(format!(
            "{} baseline-chart axis {axis} is outside a {}-coordinate chart realized over {} rows for {n} observations",
            Self::LABEL,
            chart.theta.len(),
            chart.offset_exit_theta.nrows(),
        ))
    }

    fn chart_pair(
        &self,
        chart: &LatentSurvivalOffsetGeometry,
        a: usize,
        b: usize,
    ) -> Result<ChartPair, String> {
        self.require_chart_axis(chart, a)?;
        self.require_chart_axis(chart, b)?;
        let (n, dim) = (self.likelihood_weights().len(), chart.theta.len());
        if chart.offset_exit_theta_theta.dim() != (n, dim, dim) {
            return Err(format!(
                "{} baseline-chart second partials are {:?} for {n} observations of a {dim}-coordinate chart",
                Self::LABEL,
                chart.offset_exit_theta_theta.dim()
            ));
        }
        Ok(match (is_background_axis(chart, a), is_background_axis(chart, b)) {
            (true, true) => ChartPair::Background,
            (true, false) => ChartPair::Mixed { loaded: b },
            (false, true) => ChartPair::Mixed { loaded: a },
            (false, false) => ChartPair::Loaded { a, b },
        })
    }

    /// Fixed-β first-order terms of chart axis `axis` (#2714):
    ///
    /// ```text
    ///   V_θ = −Σ w ∇ℓ·d,   g_θ = Σ w Xᵀ(−∇²ℓ d),   H_θ = Σ w Xᵀ(−∇³ℓ[d]) X,
    ///   V_m = −Σ w φ,       g_m = −Σ w Xᵀ∇φ,         H_m = −Σ w Xᵀ ∇²φ X  for `ln m`.
    /// ```
    ///
    /// The Jeffreys information is the observed Hessian, so `H_θ` is also its explicit
    /// θ-derivative.
    fn baseline_theta_psi_terms_dense(
        &self,
        block_states: &[ParameterBlockState],
        chart: &LatentSurvivalOffsetGeometry,
        axis: usize,
    ) -> Result<gam_problem::ExactNewtonJointPsiTerms, String> {
        self.require_chart_axis(chart, axis)?;
        let background = is_background_axis(chart, axis);
        let (objective_psi, score_psi, hessian_psi) =
            self.assemble_terms(block_states, "baseline-chart terms", |row, kernel| {
                if background {
                    return kernel.background(LatentBackgroundScaleOrder::First);
                }
                let d = self.chart_direction(chart, row, axis);
                let (gradient, information, third) = kernel.one_seed(&d)?;
                Ok((-gradient.dot(&d), information.dot(&d), third))
            })?;
        Ok(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        })
    }

    /// `D_βH_θ[v]` of chart axis `axis`: `−∇⁴ℓ[d, X v]`, or `−∇³φ[X v]` for `ln m` (#2714).
    fn baseline_theta_hessian_directional_derivative_dense(
        &self,
        block_states: &[ParameterBlockState],
        chart: &LatentSurvivalOffsetGeometry,
        axis: usize,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        self.require_chart_axis(chart, axis)?;
        let slices = self.slices_for(&[v])?;
        let background = is_background_axis(chart, axis);
        self.assemble_information(block_states, "baseline-chart drift", |row, kernel| {
            let moved = self.row_primary_direction_from_flat(row, &slices, v);
            Ok(if background {
                kernel.background_third(&moved, LatentBackgroundScaleOrder::First)?
            } else {
                kernel.fourth(&self.chart_direction(chart, row, axis), &moved)?
            })
        })
    }

    /// Fixed-β second-order terms of chart axes `a` and `b` (#2677), with `d_a = ∂q/∂θ_a` and
    /// `d_ab = ∂²q/∂θ_a∂θ_b`:
    ///
    /// ```text
    ///   V_ab = −Σ w (∇ℓ·d_ab + ∇²ℓ[d_a, d_b]),
    ///   g_ab = Σ w Xᵀ(−∇³ℓ[d_a, d_b] − ∇²ℓ d_ab),
    ///   H_ab = Σ w Xᵀ(−∇⁴ℓ[d_a, d_b] − ∇³ℓ[d_ab]) X.
    /// ```
    ///
    /// `ln m` with a loaded axis reads `φ` along `d_a`; `(ln m, ln m)` reads `∂φ/∂ln m`.
    fn baseline_theta_psisecond_order_terms_dense(
        &self,
        block_states: &[ParameterBlockState],
        chart: &LatentSurvivalOffsetGeometry,
        a: usize,
        b: usize,
    ) -> Result<gam_problem::ExactNewtonJointPsiSecondOrderTerms, String> {
        let pair = self.chart_pair(chart, a, b)?;
        let (objective_psi_psi, score_psi_psi, hessian_psi_psi) =
            self.assemble_terms(block_states, "baseline-chart pair terms", |row, kernel| match pair {
                ChartPair::Background => kernel.background(LatentBackgroundScaleOrder::Second),
                ChartPair::Mixed { loaded } => {
                    let d = self.chart_direction(chart, row, loaded);
                    let (_, gradient, information) =
                        kernel.background(LatentBackgroundScaleOrder::First)?;
                    let third = kernel.background_third(&d, LatentBackgroundScaleOrder::First)?;
                    Ok((gradient.dot(&d), information.dot(&d), third))
                }
                ChartPair::Loaded { a, b } => {
                    let d_a = self.chart_direction(chart, row, a);
                    let d_b = self.chart_direction(chart, row, b);
                    let d_ab = self.chart_second_direction(chart, row, a, b);
                    let (gradient, information, third_a) = kernel.one_seed(&d_a)?;
                    Ok((
                        -gradient.dot(&d_ab) + d_a.dot(&information.dot(&d_b)),
                        third_a.dot(&d_b) + information.dot(&d_ab),
                        kernel.fourth(&d_a, &d_b)? + kernel.third(&d_ab)?,
                    ))
                }
            })?;
        Ok(gam_problem::ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi,
            hessian_psi_psi_operator: None,
        })
    }

    /// `{D_βH_ab[e_γ]}` over every coefficient axis (#4510): each term of
    /// [`Self::baseline_theta_psisecond_order_terms_dense`]'s `H_ab` with one more seed.
    fn baseline_theta_psisecond_order_hessian_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        chart: &LatentSurvivalOffsetGeometry,
        a: usize,
        b: usize,
    ) -> Result<Vec<Array2<f64>>, String> {
        let pair = self.chart_pair(chart, a, b)?;
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "baseline-chart pair drift",
            |row, kernel, primary| {
                Ok(match pair {
                    ChartPair::Background => {
                        kernel.background_third(primary, LatentBackgroundScaleOrder::Second)?
                    }
                    ChartPair::Mixed { loaded } => {
                        kernel.background_fourth(&self.chart_direction(chart, row, loaded), primary)?
                    }
                    ChartPair::Loaded { a, b } => {
                        let d_a = self.chart_direction(chart, row, a);
                        let d_b = self.chart_direction(chart, row, b);
                        let d_ab = self.chart_second_direction(chart, row, a, b);
                        kernel.fifth(&d_a, &d_b, primary)? + kernel.fourth(&d_ab, primary)?
                    }
                })
            },
        )
    }

    /// `{D²_βH_θ[v, e_γ]}` over every coefficient axis (#4510): `−∇⁵ℓ[d, X v, e_γ]`, or
    /// `−∇⁴φ[X v, e_γ]` for `ln m`.
    fn baseline_theta_psihessian_second_directional_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        chart: &LatentSurvivalOffsetGeometry,
        axis: usize,
        v: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.require_chart_axis(chart, axis)?;
        let slices = self.slices_for(&[v])?;
        let background = is_background_axis(chart, axis);
        self.joint_hessian_axes_from_primary_lifts(
            block_states,
            "baseline-chart second drift",
            |row, kernel, primary| {
                let moved = self.row_primary_direction_from_flat(row, &slices, v);
                Ok(if background {
                    kernel.background_fourth(&moved, primary)?
                } else {
                    kernel.fifth(&self.chart_direction(chart, row, axis), &moved, primary)?
                })
            },
        )
    }
}

impl LatentWindowFamily for LatentSurvivalFamily {
    const LABEL: &'static str = "latent-survival";
    const MOVING_TIMES: usize = 4;

    fn likelihood_weights(&self) -> &Array1<f64> {
        &self.weights
    }

    fn time_design(&self, primary: usize) -> &Array2<f64> {
        [
            &self.x_time_entry,
            &self.x_time_exit,
            &self.x_time_derivative_exit,
            &self.x_time_right,
        ][primary]
    }

    fn mean_design(&self) -> &DesignMatrix {
        &self.x_mean
    }

    fn estimates_log_sigma(&self) -> bool {
        self.latent_sd_fixed.is_none()
    }

    fn chart(&self) -> Option<&Arc<LatentSurvivalOffsetGeometry>> {
        self.baseline_theta_rows.as_ref()
    }

    fn row_kernels<'a>(
        &'a self,
        block_states: &[ParameterBlockState],
    ) -> Result<impl Fn(usize) -> Result<LatentRowKernel<'a>, LatentSurvivalError> + Sync, String>
    {
        let (q_entry, q_exit, qdot_exit, mu) = self.split_time_eta(block_states)?;
        let q_right = self.time_q_right(block_states)?;
        let sigma = self.latent_sd(block_states)?;
        let outcome = LatentRowOutcome::Survival {
            include_log_sigma: self.estimates_log_sigma(),
        };
        Ok(move |row: usize| {
            let point = LatentSurvivalPrimaryPoint {
                q_entry: q_entry[row],
                q_exit: q_exit[row],
                qdot_exit: qdot_exit[row],
                q_right: q_right[row],
                mu: mu[row],
                sigma,
            };
            Ok(LatentRowKernel {
                quadctx: &self.quadctx,
                row: self.build_row_at(row, point.q_entry, point.q_exit, point.qdot_exit, point.q_right)?,
                point,
                outcome,
            })
        })
    }
}

/// The binary deployment holds `q̇_exit = 1` and reads no interval bound, so only the entry and
/// exit primaries move.
impl LatentWindowFamily for LatentBinaryFamily {
    const LABEL: &'static str = "latent-binary";
    const MOVING_TIMES: usize = 2;

    fn likelihood_weights(&self) -> &Array1<f64> {
        &self.weights
    }

    fn time_design(&self, primary: usize) -> &Array2<f64> {
        [&self.x_time_entry, &self.x_time_exit][primary]
    }

    fn mean_design(&self) -> &DesignMatrix {
        &self.x_mean
    }

    fn estimates_log_sigma(&self) -> bool {
        false
    }

    fn chart(&self) -> Option<&Arc<LatentSurvivalOffsetGeometry>> {
        self.baseline_theta_rows.as_ref()
    }

    fn row_kernels<'a>(
        &'a self,
        block_states: &[ParameterBlockState],
    ) -> Result<impl Fn(usize) -> Result<LatentRowKernel<'a>, LatentSurvivalError> + Sync, String>
    {
        let (q_entry, q_exit, mu) = self.split_time_eta(block_states)?;
        Ok(move |row: usize| {
            Ok(LatentRowKernel {
                quadctx: &self.quadctx,
                row: self.build_right_censored_row_at(row, q_entry[row], q_exit[row])?,
                point: LatentSurvivalPrimaryPoint {
                    q_entry: q_entry[row],
                    q_exit: q_exit[row],
                    qdot_exit: 1.0,
                    q_right: q_exit[row],
                    mu: mu[row],
                    sigma: self.latent_sd,
                },
                outcome: LatentRowOutcome::Binary {
                    event: self.event_target[row],
                },
            })
        })
    }
}
