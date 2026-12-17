//! What the latent families sum over their rows, written once for the survival and the binary
//! deployment.
//!
//! A deployment says what one row contributes, in the row's primaries
//! `(q_entry, q_exit, q̇_exit, q_right, μ, ln σ)`, and which time designs move those primaries
//! ([`LatentRowFamily`]). The passes weight the rows, pull them back to the coefficients and add
//! them up in the fixed chunks of [`deterministic_latent_survival_row_reduction`]. So every pass
//! runs in parallel, and two passes that read the same row function add it up in the same order.
//! The joint-Newton accept test depends on the second: it compares
//! [`LatentRowFamily::summed_log_likelihood`] at a trial point with the likelihood the gradient
//! pass returned at the base point (#2714).

use super::*;

/// One row of positive weight at a pass's coefficients.
pub(super) struct LatentPassRow<'a> {
    pub(super) row_idx: usize,
    pub(super) kernels: RowKernels<'a>,
    pub(super) row: LatentSurvivalRow,
    pub(super) point: LatentSurvivalPrimaryPoint,
}

pub(super) type RowResult<T> = Result<T, LatentSurvivalError>;

/// A value, a gradient and a symmetric matrix over a row's primaries or over the coefficients.
pub(super) type LatentChannels = (f64, Array1<f64>, Array2<f64>);

/// The unit vector `e_index` of length `len`.
pub(super) fn unit_axis(index: usize, len: usize) -> Array1<f64> {
    let mut axis = Array1::<f64>::zeros(len);
    axis[index] = 1.0;
    axis
}

/// A latent family as its rows.
///
/// `ℓ` is a row's log-likelihood and `φ = ∂ℓ/∂ln m` its derivative along the background scale of a
/// loaded/unloaded hazard (#2714). Directions are over the primaries.
pub(super) trait LatentRowFamily: Sync {
    /// The deployment's name in refusals.
    const LABEL: &'static str;

    fn row_weights(&self) -> &Array1<f64>;
    fn mean_design(&self) -> &DesignMatrix;
    /// The time designs, each with the primary it moves, in the order of the primaries.
    fn time_designs(&self) -> SmallVec<[(usize, &Array2<f64>); 4]>;
    /// Whether `ln σ` is a coefficient.
    fn estimates_sigma(&self) -> bool;
    /// The rows at `block_states`, by index.
    fn rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> RowResult<impl Fn(usize) -> RowResult<LatentPassRow<'a>> + Sync>;

    /// `ℓ`, equal in every bit to [`Self::row_channels`]'s value.
    fn row_value(&self, at: &LatentPassRow<'_>) -> RowResult<f64>;
    /// `(ℓ, ∇ℓ, −∇²ℓ)`.
    fn row_channels(&self, at: &LatentPassRow<'_>) -> RowResult<LatentChannels>;
    /// `(∇ℓ, −∇²ℓ, −∇³ℓ[u])`.
    fn row_one_seed(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
    ) -> RowResult<(Array1<f64>, Array2<f64>, Array2<f64>)>;
    /// `−∇³ℓ[u]`.
    fn row_third(&self, at: &LatentPassRow<'_>, u: &Array1<f64>) -> RowResult<Array2<f64>>;
    /// `−∇⁴ℓ[u, v]`.
    fn row_fourth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> RowResult<Array2<f64>>;
    /// `−∇⁵ℓ[u, v, w]`.
    fn row_fifth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
        w: &Array1<f64>,
    ) -> RowResult<Array2<f64>>;
    /// `(φ, ∇φ, ∇²φ)`, or the same of `∂φ/∂ln m` at order `Second`.
    fn row_scale_channels(
        &self,
        at: &LatentPassRow<'_>,
        order: LatentBackgroundScaleOrder,
    ) -> RowResult<LatentChannels>;
    /// `∇³φ[u]`.
    fn row_scale_third(&self, at: &LatentPassRow<'_>, u: &Array1<f64>) -> RowResult<Array2<f64>>;
    /// `∇⁴φ[u, v]`.
    fn row_scale_fourth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> RowResult<Array2<f64>>;
    /// `∇³(∂φ/∂ln m)[u]`.
    fn row_second_scale_third(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
    ) -> RowResult<Array2<f64>>;

    fn joint_slices(&self) -> LatentSurvivalJointSlices {
        let time_end = self.time_designs()[0].1.ncols();
        let mean_end = time_end + self.mean_design().ncols();
        let log_sigma = self.estimates_sigma().then_some(mean_end..mean_end + 1);
        LatentSurvivalJointSlices {
            time: 0..time_end,
            mean: time_end..mean_end,
            total: log_sigma.as_ref().map_or(mean_end, |range| range.end),
            log_sigma,
        }
    }

    /// The joint slices, once every direction has one entry per coefficient.
    fn slices_for(
        &self,
        pass: &str,
        directions: &[&Array1<f64>],
    ) -> Result<LatentSurvivalJointSlices, String> {
        let slices = self.joint_slices();
        match directions.iter().find(|direction| direction.len() != slices.total) {
            Some(direction) => Err(format!(
                "latent {} {pass}: direction length {} against {} coefficients",
                Self::LABEL,
                direction.len(),
                slices.total
            )),
            None => Ok(slices),
        }
    }

    /// `X_i d`: how the coefficient direction `d` moves the row's primaries.
    fn row_primary_direction_from_flat(
        &self,
        row: usize,
        slices: &LatentSurvivalJointSlices,
        d_beta_flat: &Array1<f64>,
    ) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
        let d_time = d_beta_flat.slice(s![slices.time.clone()]);
        for (primary, design) in self.time_designs() {
            out[primary] = design.row(row).dot(&d_time);
        }
        out[LATENT_SURVIVAL_PRIMARY_MU] = self
            .mean_design()
            .dot_row_view(row, d_beta_flat.slice(s![slices.mean.clone()]));
        if let Some(range) = &slices.log_sigma {
            out[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA] = d_beta_flat[range.start];
        }
        out
    }

    /// The primaries some coefficient moves in this row.
    fn moved_primaries(&self, row: usize, slices: &LatentSurvivalJointSlices) -> SmallVec<[usize; 6]> {
        let mut moved: SmallVec<[usize; 6]> = self
            .time_designs()
            .iter()
            .filter(|(_, design)| design.row(row).iter().any(|&value| value != 0.0))
            .map(|&(primary, _)| primary)
            .collect();
        if !slices.mean.is_empty() {
            moved.push(LATENT_SURVIVAL_PRIMARY_MU);
        }
        if slices.log_sigma.is_some() {
            moved.push(LATENT_SURVIVAL_PRIMARY_LOG_SIGMA);
        }
        moved
    }

    /// `target += w X_iᵀ g`.
    fn add_pullback_primary_gradient(
        &self,
        target: &mut Array1<f64>,
        row: usize,
        slices: &LatentSurvivalJointSlices,
        primary_gradient: &Array1<f64>,
        weight: f64,
    ) -> Result<(), String> {
        for (primary, design) in self.time_designs() {
            let scale =
                checked_weighted_row_value(weight, primary_gradient[primary], row, "primary gradient")?;
            if scale == 0.0 {
                continue;
            }
            for (slot, &x) in design.row(row).iter().enumerate() {
                if x != 0.0 {
                    target[slices.time.start + slot] += scale * x;
                }
            }
        }
        let mean_scale = checked_weighted_row_value(
            weight,
            primary_gradient[LATENT_SURVIVAL_PRIMARY_MU],
            row,
            "mean gradient",
        )?;
        if mean_scale != 0.0 {
            self.mean_design()
                .axpy_row_into(row, mean_scale, &mut target.slice_mut(s![slices.mean.clone()]))
                .map_err(|error| {
                    format!("latent {} mean gradient of row {row}: {error}", Self::LABEL)
                })?;
        }
        if let Some(range) = &slices.log_sigma {
            target[range.start] += checked_weighted_row_value(
                weight,
                primary_gradient[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA],
                row,
                "log-sigma gradient",
            )?;
        }
        Ok(())
    }

    /// `target += X_iᵀ F X_i` for a symmetric `F`, of which only `F[a, b]` with `a ≤ b` is read.
    fn add_pullback_primary_hessian(
        &self,
        target: &mut Array2<f64>,
        row: usize,
        slices: &LatentSurvivalJointSlices,
        primary_hessian: &Array2<f64>,
    ) -> Result<(), String> {
        let designs = self.time_designs();
        {
            let time_target = &mut target.slice_mut(s![slices.time.clone(), slices.time.clone()]);
            for &(a, design) in &designs {
                dense_outer_accumulate(time_target, primary_hessian[[a, a]], design.row(row));
            }
            for (second, &(b, right)) in designs.iter().enumerate() {
                for &(a, left) in &designs[..second] {
                    let weight = primary_hessian[[a, b]];
                    if weight != 0.0 {
                        dense_symmetric_cross_accumulate(
                            time_target,
                            weight,
                            left.row(row),
                            right.row(row),
                        );
                    }
                }
            }
        }

        let refused = |error: String| {
            format!("latent {} mean information of row {row}: {error}", Self::LABEL)
        };
        self.mean_design()
            .syr_row_into_view(
                row,
                primary_hessian[[LATENT_SURVIVAL_PRIMARY_MU, LATENT_SURVIVAL_PRIMARY_MU]],
                target.slice_mut(s![slices.mean.clone(), slices.mean.clone()]),
            )
            .map_err(refused)?;
        let mean_row = self
            .mean_design()
            .try_row_chunk(row..row + 1)
            .map_err(|error| refused(error.to_string()))?;
        let mean_row = mean_row.row(0);

        let mut cross = |weight: f64, first: (usize, ArrayView1<'_, f64>), second: (usize, ArrayView1<'_, f64>)| {
            if weight == 0.0 {
                return;
            }
            for (i, &x) in first.1.iter().enumerate() {
                if x == 0.0 {
                    continue;
                }
                for (j, &y) in second.1.iter().enumerate() {
                    if y == 0.0 {
                        continue;
                    }
                    target[[first.0 + i, second.0 + j]] += weight * x * y;
                    target[[second.0 + j, first.0 + i]] += weight * y * x;
                }
            }
        };
        for &(primary, design) in &designs {
            cross(
                primary_hessian[[primary, LATENT_SURVIVAL_PRIMARY_MU]],
                (slices.time.start, design.row(row)),
                (slices.mean.start, mean_row),
            );
        }
        if let Some(range) = &slices.log_sigma {
            const SIGMA: usize = LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
            let one = ndarray::aview1(&[1.0]);
            for &(primary, design) in &designs {
                cross(
                    primary_hessian[[primary, SIGMA]],
                    (slices.time.start, design.row(row)),
                    (range.start, one),
                );
            }
            cross(
                primary_hessian[[LATENT_SURVIVAL_PRIMARY_MU, SIGMA]],
                (slices.mean.start, mean_row),
                (range.start, one),
            );
            target[[range.start, range.start]] += primary_hessian[[SIGMA, SIGMA]];
        }
        Ok(())
    }

    /// Adds up `add(row, weight, ·)` over the rows of positive weight. The weights are validated
    /// before any row is read, and a row of weight zero is never built.
    fn sum_rows<Acc: Send>(
        &self,
        block_states: &[ParameterBlockState],
        init: impl Fn() -> Acc + Sync,
        add: impl Fn(&LatentPassRow<'_>, f64, &mut Acc) -> Result<(), String> + Sync,
        combine: impl FnMut(&mut Acc, Acc),
    ) -> Result<Acc, String> {
        let weights =
            ValidatedLikelihoodWeights::new(self.row_weights(), &format!("latent-{}", Self::LABEL))?;
        let row_at = self.rows_at(block_states)?;
        deterministic_latent_survival_row_reduction(
            self.row_weights().len(),
            init,
            |row_idx, acc| {
                let weight = weights.at(row_idx);
                if weight == 0.0 {
                    return Ok(());
                }
                add(&row_at(row_idx)?, weight, acc)
            },
            combine,
        )
    }

    /// `(Σ w v, Σ w X_iᵀ g, Σ w X_iᵀ F X_i)` of the rows' `(v, g, F)`. `quantity` names them in
    /// refusals.
    fn sum_channels(
        &self,
        block_states: &[ParameterBlockState],
        quantity: &str,
        channels: impl Fn(&LatentPassRow<'_>) -> RowResult<LatentChannels> + Sync,
    ) -> Result<LatentChannels, String> {
        let slices = self.joint_slices();
        let total = slices.total;
        let (value, gradient, information) = self.sum_rows(
            block_states,
            || {
                (
                    CompensatedRowSum::default(),
                    Array1::<f64>::zeros(total),
                    Array2::<f64>::zeros((total, total)),
                )
            },
            |at, weight, (value, gradient, information)| {
                let (row_value, row_gradient, row_information) = channels(at)?;
                value.add(checked_weighted_row_value(weight, row_value, at.row_idx, quantity)?);
                self.add_pullback_primary_gradient(
                    gradient,
                    at.row_idx,
                    &slices,
                    &row_gradient,
                    weight,
                )?;
                let row_information =
                    checked_weighted_row_matrix(weight, &row_information, at.row_idx, quantity)?;
                self.add_pullback_primary_hessian(information, at.row_idx, &slices, &row_information)
            },
            |sums, chunk| {
                sums.0.add(chunk.0.value());
                sums.1 += &chunk.1;
                sums.2 += &chunk.2;
            },
        )?;
        let value = require_finite_likelihood_scalar(value.value(), quantity)?;
        require_finite_likelihood_vector(&gradient, quantity)?;
        require_finite_likelihood_matrix(&information, quantity)?;
        Ok((value, gradient, information))
    }

    /// `Σ w X_iᵀ F X_i` of the rows' `F`.
    fn sum_information(
        &self,
        block_states: &[ParameterBlockState],
        quantity: &str,
        information: impl Fn(&LatentPassRow<'_>) -> RowResult<Array2<f64>> + Sync,
    ) -> Result<Array2<f64>, String> {
        let slices = self.joint_slices();
        let summed = self.sum_rows(
            block_states,
            || Array2::<f64>::zeros((slices.total, slices.total)),
            |at, weight, sum| {
                let row = checked_weighted_row_matrix(weight, &information(at)?, at.row_idx, quantity)?;
                self.add_pullback_primary_hessian(sum, at.row_idx, &slices, &row)
            },
            |sum, chunk| *sum += &chunk,
        )?;
        require_finite_likelihood_matrix(&summed, quantity)?;
        Ok(summed)
    }

    /// The log-likelihood, added up as [`Self::evaluate_exact_newton_joint_gradient_dense`] adds
    /// it up, so the two agree in every bit (#2714).
    fn summed_log_likelihood(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        let sum = self.sum_rows(
            block_states,
            CompensatedRowSum::default,
            |at, weight, sum| {
                sum.add(checked_weighted_row_value(
                    weight,
                    self.row_value(at)?,
                    at.row_idx,
                    "log likelihood",
                )?);
                Ok(())
            },
            |sum, chunk| sum.add(chunk.value()),
        )?;
        require_finite_likelihood_scalar(sum.value(), "log likelihood")
    }

    /// `(Σ w ℓ, Σ w X_iᵀ ∇ℓ)`.
    fn evaluate_exact_newton_joint_gradient_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let slices = self.joint_slices();
        let (value, gradient) = self.sum_rows(
            block_states,
            || (CompensatedRowSum::default(), Array1::<f64>::zeros(slices.total)),
            |at, weight, (value, gradient)| {
                let (row_value, row_gradient, _) = self.row_channels(at)?;
                value.add(checked_weighted_row_value(
                    weight,
                    row_value,
                    at.row_idx,
                    "log likelihood",
                )?);
                self.add_pullback_primary_gradient(
                    gradient,
                    at.row_idx,
                    &slices,
                    &row_gradient,
                    weight,
                )
            },
            |sums, chunk| {
                sums.0.add(chunk.0.value());
                sums.1 += &chunk.1;
            },
        )?;
        let value = require_finite_likelihood_scalar(value.value(), "log likelihood")?;
        require_finite_likelihood_vector(&gradient, "gradient")?;
        Ok((value, gradient))
    }

    /// The log-likelihood, its gradient and the observed information.
    fn evaluate_exact_newton_joint_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<LatentChannels, String> {
        self.sum_channels(block_states, "log likelihood, gradient and Hessian", |at| {
            self.row_channels(at)
        })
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

    /// `H v` without the `p × p` matrix.
    fn joint_hessian_product(
        &self,
        block_states: &[ParameterBlockState],
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        let slices = self.slices_for("Hessian product", &[v])?;
        let product = self.sum_rows(
            block_states,
            || Array1::<f64>::zeros(slices.total),
            |at, weight, product| {
                let (_, _, information) = self.row_channels(at)?;
                let moved = information.dot(&self.row_primary_direction_from_flat(at.row_idx, &slices, v));
                self.add_pullback_primary_gradient(product, at.row_idx, &slices, &moved, weight)
            },
            |product, chunk| *product += &chunk,
        )?;
        require_finite_likelihood_vector(&product, "Hessian product")?;
        Ok(product)
    }

    /// `D_β H[d]`.
    fn exact_newton_joint_hessian_directional_derivative_dense(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = self.slices_for("joint dH", &[d_beta_flat])?;
        self.sum_information(block_states, "contracted third", |at| {
            self.row_third(
                at,
                &self.row_primary_direction_from_flat(at.row_idx, &slices, d_beta_flat),
            )
        })
    }

    /// `D²_β H[u, v]`.
    fn exact_newton_joint_hessian_second_directional_derivative_dense(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = self.slices_for("joint d2H", &[d_beta_u_flat, d_beta_v_flat])?;
        self.sum_information(block_states, "contracted fourth", |at| {
            self.row_fourth(
                at,
                &self.row_primary_direction_from_flat(at.row_idx, &slices, d_beta_u_flat),
                &self.row_primary_direction_from_flat(at.row_idx, &slices, d_beta_v_flat),
            )
        })
    }

    /// `{D_β H[e_a]}` over every coefficient axis, which the joint-Newton Jeffreys term reads on
    /// every cycle (#2714).
    fn exact_newton_joint_hessian_directional_derivative_all_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Vec<Array2<f64>>, String> {
        self.joint_hessian_axes_from_primary_lifts(block_states, "contracted third", |at, seed| {
            self.row_third(at, seed)
        })
    }

    /// `{D³_β H[u, v, e_a]}` over every coefficient axis, which an armed Jeffreys term's exact
    /// outer Hessian reads (#2677).
    fn exact_newton_joint_hessian_third_directional_derivative_all_axes_dense(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let slices = self.slices_for("joint d3H", &[d_beta_u_flat, d_beta_v_flat])?;
        self.joint_hessian_axes_from_primary_lifts(block_states, "contracted fifth", |at, seed| {
            self.row_fifth(
                at,
                &self.row_primary_direction_from_flat(at.row_idx, &slices, d_beta_u_flat),
                &self.row_primary_direction_from_flat(at.row_idx, &slices, d_beta_v_flat),
                seed,
            )
        })
    }

    /// Every canonical axis `e_a` of a joint-Hessian derivative whose row kernel is linear in one
    /// primary seed, from one lift per row along every primary `e_γ` its designs move:
    ///
    /// ```text
    ///   D[e_a]_i = X_iᵀ (Σ_γ (X_i e_a)_γ F_{i,γ}) X_i
    /// ```
    ///
    /// `lift` returns the row kernel `F_{i,γ}`; `channel` names it in refusals. The lifts are kept
    /// per row (at most six `6 × 6` matrices) and the axes are added up one at a time, so the
    /// memory in flight is `O(n + p²)` beside the `p³` result.
    fn joint_hessian_axes_from_primary_lifts(
        &self,
        block_states: &[ParameterBlockState],
        channel: &str,
        lift: impl Fn(&LatentPassRow<'_>, &Array1<f64>) -> RowResult<Array2<f64>> + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};

        let weights =
            ValidatedLikelihoodWeights::new(self.row_weights(), &format!("latent-{}", Self::LABEL))?;
        let row_at = self.rows_at(block_states)?;
        let slices = self.joint_slices();
        let total = slices.total;
        let n = self.row_weights().len();
        let row_lifts = (0..n)
            .into_par_iter()
            .map(|row_idx| -> RowResult<Vec<(usize, Array2<f64>)>> {
                if weights.at(row_idx) == 0.0 {
                    return Ok(Vec::new());
                }
                let at = row_at(row_idx)?;
                self.moved_primaries(row_idx, &slices)
                    .into_iter()
                    .map(|gamma| {
                        lift(&at, &unit_axis(gamma, LATENT_SURVIVAL_PRIMARY_DIM))
                            .map(|kernel| (gamma, kernel))
                    })
                    .collect()
            })
            .collect::<RowResult<Vec<_>>>()?;
        (0..total)
            .map(|axis| {
                let axis = unit_axis(axis, total);
                let summed = deterministic_latent_survival_row_reduction(
                    n,
                    || Array2::<f64>::zeros((total, total)),
                    |row_idx, sum: &mut Array2<f64>| {
                        if row_lifts[row_idx].is_empty() {
                            return Ok(());
                        }
                        let direction = self.row_primary_direction_from_flat(row_idx, &slices, &axis);
                        let mut combined = Array2::<f64>::zeros((
                            LATENT_SURVIVAL_PRIMARY_DIM,
                            LATENT_SURVIVAL_PRIMARY_DIM,
                        ));
                        for (gamma, kernel) in &row_lifts[row_idx] {
                            if direction[*gamma] != 0.0 {
                                combined.scaled_add(direction[*gamma], kernel);
                            }
                        }
                        let row = checked_weighted_row_matrix(
                            weights.at(row_idx),
                            &combined,
                            row_idx,
                            channel,
                        )?;
                        self.add_pullback_primary_hessian(sum, row_idx, &slices, &row)
                    },
                    |sum, chunk| *sum += &chunk,
                )?;
                require_finite_likelihood_matrix(&summed, channel)?;
                Ok(summed)
            })
            .collect()
    }

    /// `∇²_β tr(W · H(β))` for a symmetric trace weight `W`, in one row pass (#2714).
    ///
    /// The exact Jeffreys completion otherwise contracts `W` against `p(p+1)/2`
    /// full-data passes `H''[e_a, e_b]`, and every pass rebuilds every row's
    /// kernel bundles. The contraction only needs each row's primary
    /// coordinates:
    ///
    /// ```text
    ///   Σ_cd W_cd H''[e_a, e_b]_cd = Σ_i w_i · x_aᵀ M_i x_b,
    ///   M_i = Σ_γδ Wp_i[γ, δ] · F_i(e_γ, e_δ),   Wp_i = X_i W X_iᵀ,
    /// ```
    ///
    /// where `F_i(u, v)` is the row's [`Self::row_fourth`] and `X_i` its primary
    /// Jacobian. `F_i` is symmetric in `(u, v)`, so the sum runs over the upper
    /// triangle with the off-diagonal weight doubled: at most 21 row jets per row,
    /// independent of `p`. Linear in `W` and never factorizes it, so a signed
    /// weight carrying gate or floor motion is admitted as the trait requires.
    fn jeffreys_information_contracted_trace_hessian_dense(
        &self,
        block_states: &[ParameterBlockState],
        weight: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = self.joint_slices();
        let total = slices.total;
        if weight.dim() != (total, total) {
            return Err(format!(
                "latent {} contracted trace Hessian: weight shape {:?}, expected ({total}, {total})",
                Self::LABEL,
                weight.dim()
            ));
        }
        let primary_axis = |primary: usize| unit_axis(primary, LATENT_SURVIVAL_PRIMARY_DIM);
        let shape = (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM);
        let summed = self.sum_rows(
            block_states,
            || Array2::<f64>::zeros((total, total)),
            |at, row_weight, sum| {
                let moved = self.moved_primaries(at.row_idx, &slices);
                // Wp[γ, δ] = x_γᵀ W x_δ with x_δ = X_iᵀ e_δ.
                let mut primary_weight = Array2::<f64>::zeros(shape);
                for &delta in &moved {
                    let mut x_delta = Array1::<f64>::zeros(total);
                    self.add_pullback_primary_gradient(
                        &mut x_delta,
                        at.row_idx,
                        &slices,
                        &primary_axis(delta),
                        1.0,
                    )?;
                    primary_weight
                        .column_mut(delta)
                        .assign(&self.row_primary_direction_from_flat(
                            at.row_idx,
                            &slices,
                            &weight.dot(&x_delta),
                        ));
                }
                let mut contracted = Array2::<f64>::zeros(shape);
                for (first, &gamma) in moved.iter().enumerate() {
                    for &delta in &moved[first..] {
                        let pair_weight = if gamma == delta {
                            primary_weight[[gamma, gamma]]
                        } else {
                            primary_weight[[gamma, delta]] + primary_weight[[delta, gamma]]
                        };
                        if pair_weight != 0.0 {
                            let fourth =
                                self.row_fourth(at, &primary_axis(gamma), &primary_axis(delta))?;
                            contracted.scaled_add(pair_weight, &fourth);
                        }
                    }
                }
                let row = checked_weighted_row_matrix(
                    row_weight,
                    &contracted,
                    at.row_idx,
                    "contracted trace fourth",
                )?;
                self.add_pullback_primary_hessian(sum, at.row_idx, &slices, &row)
            },
            |sum, chunk| *sum += &chunk,
        )?;
        require_finite_likelihood_matrix(&summed, "contracted trace Hessian")?;
        Ok(summed)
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

    fn time_designs(&self) -> SmallVec<[(usize, &Array2<f64>); 4]> {
        SmallVec::from([
            (LATENT_SURVIVAL_PRIMARY_Q_ENTRY, &self.x_time_entry),
            (LATENT_SURVIVAL_PRIMARY_Q_EXIT, &self.x_time_exit),
            (LATENT_SURVIVAL_PRIMARY_QDOT_EXIT, &self.x_time_derivative_exit),
            (LATENT_SURVIVAL_PRIMARY_Q_RIGHT, &self.x_time_right),
        ])
    }

    fn estimates_sigma(&self) -> bool {
        self.latent_sd_fixed.is_none()
    }

    fn rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> RowResult<impl Fn(usize) -> RowResult<LatentPassRow<'a>> + Sync> {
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
            Ok(LatentPassRow {
                row_idx,
                kernels: self.kernels.row(row_idx),
                row: self.build_row_at(
                    row_idx,
                    point.q_entry,
                    point.q_exit,
                    point.qdot_exit,
                    point.q_right,
                )?,
                point,
            })
        })
    }

    fn row_value(&self, at: &LatentPassRow<'_>) -> RowResult<f64> {
        latent_survival_row_primary_value(at.kernels, &at.row, at.point, self.estimates_sigma())
    }

    fn row_channels(&self, at: &LatentPassRow<'_>) -> RowResult<LatentChannels> {
        latent_survival_row_primary_gradient_hessian(
            at.kernels,
            &at.row,
            at.point,
            self.estimates_sigma(),
        )
    }

    fn row_one_seed(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
    ) -> RowResult<(Array1<f64>, Array2<f64>, Array2<f64>)> {
        latent_survival_row_primary_one_seed_channels(
            at.kernels,
            &at.row,
            at.point,
            u,
            self.estimates_sigma(),
        )
    }

    fn row_third(&self, at: &LatentPassRow<'_>, u: &Array1<f64>) -> RowResult<Array2<f64>> {
        latent_survival_row_primary_third_contracted(
            at.kernels,
            &at.row,
            at.point,
            u,
            self.estimates_sigma(),
        )
    }

    fn row_fourth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_survival_row_primary_fourth_contracted(
            at.kernels,
            &at.row,
            at.point,
            u,
            v,
            self.estimates_sigma(),
        )
    }

    fn row_fifth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
        w: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_survival_row_primary_fifth_contracted(
            at.kernels,
            &at.row,
            at.point,
            u,
            v,
            w,
            self.estimates_sigma(),
        )
    }

    fn row_scale_channels(
        &self,
        at: &LatentPassRow<'_>,
        order: LatentBackgroundScaleOrder,
    ) -> RowResult<LatentChannels> {
        latent_survival_row_background_scale_channels(
            at.kernels,
            &at.row,
            at.point,
            self.estimates_sigma(),
            order,
        )
    }

    fn row_scale_third(&self, at: &LatentPassRow<'_>, u: &Array1<f64>) -> RowResult<Array2<f64>> {
        latent_survival_row_unloaded_scale_third(
            at.kernels,
            &at.row,
            at.point,
            u,
            self.estimates_sigma(),
        )
    }

    fn row_scale_fourth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_survival_row_unloaded_scale_fourth(
            at.kernels,
            &at.row,
            at.point,
            u,
            v,
            self.estimates_sigma(),
        )
    }

    fn row_second_scale_third(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_survival_row_unloaded_scale_second_third(
            at.kernels,
            &at.row,
            at.point,
            u,
            self.estimates_sigma(),
        )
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

    fn time_designs(&self) -> SmallVec<[(usize, &Array2<f64>); 4]> {
        SmallVec::from_slice(&[
            (LATENT_SURVIVAL_PRIMARY_Q_ENTRY, &self.x_time_entry),
            (LATENT_SURVIVAL_PRIMARY_Q_EXIT, &self.x_time_exit),
        ])
    }

    fn estimates_sigma(&self) -> bool {
        false
    }

    fn rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> RowResult<impl Fn(usize) -> RowResult<LatentPassRow<'a>> + Sync> {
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
            Ok(LatentPassRow {
                row_idx,
                kernels: self.kernels.row(row_idx),
                row: self.build_right_censored_row_at(row_idx, point.q_entry, point.q_exit)?,
                point,
            })
        })
    }

    fn row_value(&self, at: &LatentPassRow<'_>) -> RowResult<f64> {
        let log_survival = latent_survival_row_primary_value(at.kernels, &at.row, at.point, false)?;
        binary_log_likelihood_from_log_survival(log_survival, self.event_target[at.row_idx])
    }

    fn row_channels(&self, at: &LatentPassRow<'_>) -> RowResult<LatentChannels> {
        let (log_survival, survival_gradient, survival_hessian) =
            latent_survival_row_primary_gradient_hessian(at.kernels, &at.row, at.point, false)?;
        let binary = binary_from_log_survival(log_survival, self.event_target[at.row_idx])?;
        let mut information = binary.grad_scale * survival_hessian;
        for ((a, b), entry) in information.indexed_iter_mut() {
            *entry += binary.outer_scale * survival_gradient[a] * survival_gradient[b];
        }
        Ok((binary.log_lik, binary.grad_scale * &survival_gradient, information))
    }

    fn row_one_seed(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
    ) -> RowResult<(Array1<f64>, Array2<f64>, Array2<f64>)> {
        latent_binary_row_one_seed_channels(
            at.kernels,
            &at.row,
            at.point,
            self.event_target[at.row_idx],
            u,
        )
    }

    fn row_third(&self, at: &LatentPassRow<'_>, u: &Array1<f64>) -> RowResult<Array2<f64>> {
        self.row_one_seed(at, u).map(|(_, _, third)| third)
    }

    fn row_fourth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_binary_row_contracted_fourth(
            at.kernels,
            &at.row,
            at.point,
            self.event_target[at.row_idx],
            u,
            v,
        )
    }

    fn row_fifth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
        w: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_binary_row_contracted_fifth(
            at.kernels,
            &at.row,
            at.point,
            self.event_target[at.row_idx],
            u,
            v,
            w,
        )
    }

    fn row_scale_channels(
        &self,
        at: &LatentPassRow<'_>,
        order: LatentBackgroundScaleOrder,
    ) -> RowResult<LatentChannels> {
        latent_binary_row_background_scale_channels(
            at.kernels,
            &at.row,
            at.point,
            self.event_target[at.row_idx],
            order,
        )
    }

    fn row_scale_third(&self, at: &LatentPassRow<'_>, u: &Array1<f64>) -> RowResult<Array2<f64>> {
        latent_binary_row_unloaded_scale_third(
            at.kernels,
            &at.row,
            at.point,
            self.event_target[at.row_idx],
            u,
        )
    }

    fn row_scale_fourth(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_binary_row_unloaded_scale_fourth(
            at.kernels,
            &at.row,
            at.point,
            self.event_target[at.row_idx],
            u,
            v,
        )
    }

    fn row_second_scale_third(
        &self,
        at: &LatentPassRow<'_>,
        u: &Array1<f64>,
    ) -> RowResult<Array2<f64>> {
        latent_binary_row_unloaded_scale_second_third(
            at.kernels,
            &at.row,
            at.point,
            self.event_target[at.row_idx],
            u,
        )
    }
}
