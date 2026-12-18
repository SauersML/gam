//! The joint log-likelihood, gradient and Hessian on every slope frame, and the block working sets
//! read from them.

use super::*;

impl SurvivalMarginalSlopeFamily {
    /// The log-likelihood, its coefficient gradient, and the coefficient Hessian of its negative.
    pub(crate) fn evaluate_exact_newton_joint_dense(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<JointTerms, String> {
        if self.per_z_slope_active() {
            return self.evaluate_exact_newton_joint_dense_per_z(block_states);
        }
        if self.composed() {
            if self.flex_active() {
                self.validate_exact_monotonicity(block_states)?;
            }
            return self
                .row_composition(block_states)?
                .joint();
        }
        in_slope_frame!(self, P, Frame, {
            let kernel =
                SurvivalMarginalSlopeRowKernel::<P, Frame>::new(self.clone(), block_states.to_vec());
            let cache = build_row_kernel_cache(&kernel)?;
            Ok((
                row_kernel_log_likelihood(&cache),
                -row_kernel_gradient(&kernel, &cache),
                row_kernel_hessian_dense(&kernel, &cache)?,
            ))
        })
    }

    /// The log-likelihood and its coefficient gradient.
    pub(crate) fn joint_gradient(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<ExactNewtonJointGradientEvaluation, String> {
        let (log_likelihood, gradient) = if self.per_z_slope_active() {
            self.per_score_gradient(block_states)?
        } else if self.composed() {
            self.row_composition(block_states)?.joint_gradient()?
        } else {
            in_slope_frame!(self, P, Frame, {
                let kernel = SurvivalMarginalSlopeRowKernel::<P, Frame>::new(
                    self.clone(),
                    block_states.to_vec(),
                );
                let cache = build_row_kernel_cache(&kernel)?;
                (row_kernel_log_likelihood(&cache), -row_kernel_gradient(&kernel, &cache))
            })
        };
        Ok(ExactNewtonJointGradientEvaluation { log_likelihood, gradient })
    }

    pub(crate) fn evaluate_blockwise_exact_newton(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<FamilyEvaluation, String> {
        let (log_likelihood, gradient, hessian) =
            self.evaluate_exact_newton_joint_dense(block_states)?;
        let slices = block_slices(self, block_states);
        let blocks = [
            Some(slices.time),
            Some(slices.marginal),
            Some(slices.slope),
            slices.score_warp,
            slices.link_dev,
        ];
        Ok(FamilyEvaluation {
            log_likelihood,
            blockworking_sets: blocks
                .into_iter()
                .flatten()
                .map(|block| BlockWorkingSet::ExactNewton {
                    gradient: gradient.slice(s![block.clone()]).to_owned(),
                    hessian: SymmetricMatrix::Dense(
                        hessian.slice(s![block.clone(), block]).to_owned(),
                    ),
                })
                .collect(),
        })
    }

    /// `(q₀, q₁, q̇₁)` of a per-score row, with its slopes left in `slopes` and the Jacobian of all
    /// its `3 + K` primaries in the coefficients in `jacobian`.
    pub(crate) fn per_score_row_into(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        slices: &BlockSlices,
        slopes: &mut SlopeRowWorkspace,
        jacobian: &mut Array2<f64>,
    ) -> Result<[f64; 3], String> {
        let q = self.row_dynamic_q_values(row, block_states)?;
        self.fill_slope_values_for_row(row, block_states, slopes)?;
        for (primary, design, block) in [
            (PRIMARY_Q0, &self.design_entry, &slices.time),
            (PRIMARY_Q1, &self.design_exit, &slices.time),
            (PRIMARY_QD1, &self.design_derivative_exit, &slices.time),
            (PRIMARY_Q0, &self.marginal_design, &slices.marginal),
            (PRIMARY_Q1, &self.marginal_design, &slices.marginal),
        ] {
            design
                .row_chunk_into(
                    row..row + 1,
                    jacobian.slice_mut(s![primary..primary + 1, block.clone()]),
                )
                .map_err(|error| format!("per-score joint design row {row}: {error}"))?;
        }
        jacobian
            .slice_mut(s![3.., slices.slope.clone()])
            .assign(&slopes.channel_rows());
        Ok([q.q0, q.q1, q.qd1])
    }

    /// Adds the log-likelihood, the gradient and, into `hessian`, the negative Hessian of the
    /// per-score rows `rows`.
    fn add_per_score_rows(
        &self,
        rows: std::ops::Range<usize>,
        block_states: &[ParameterBlockState],
        slices: &BlockSlices,
        log_likelihood: &mut f64,
        gradient: &mut Array1<f64>,
        mut hessian: Option<&mut Array2<f64>>,
    ) -> Result<(), String> {
        let probit_scale = self.probit_frailty_scale();
        let mut row_program = VectorRowWorkspace::for_family(self)?;
        let mut slopes = self.slope_row_workspace()?;
        let mut jacobian = Array2::<f64>::zeros((3 + self.score_dim(), slices.total));
        for row in rows {
            let [q0, q1, qd1] =
                self.per_score_row_into(row, block_states, slices, &mut slopes, &mut jacobian)?;
            let z_row = self.z.row(row);
            let z = z_row.as_slice().ok_or("per-score joint score row must be contiguous")?;
            *log_likelihood -= row_program.evaluate_row(
                row,
                q0,
                q1,
                qd1,
                slopes.values(),
                z,
                self.weights[row],
                self.entry_weight(row),
                self.event[row],
                self.derivative_guard,
                probit_scale,
            )?;
            let (row_gradient, row_hessian) = row_program.derivatives();
            *gradient -= &jacobian.t().dot(&row_gradient);
            if let Some(hessian) = hessian.as_deref_mut() {
                *hessian += &jacobian.t().dot(&row_hessian.dot(&jacobian));
            }
        }
        Ok(())
    }

    /// The joint terms of a per-score slope, whose rows have one slope primary per score.
    pub(crate) fn evaluate_exact_newton_joint_dense_per_z(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<JointTerms, String> {
        let slices = block_slices(self, block_states);
        let total = slices.total;
        let zero = || (0.0, Array1::zeros(total), Array2::zeros((total, total)));
        let sum = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |rows| -> Result<JointTerms, String> {
                let (mut value, mut gradient, mut hessian) = zero();
                self.add_per_score_rows(
                    rows,
                    block_states,
                    &slices,
                    &mut value,
                    &mut gradient,
                    Some(&mut hessian),
                )?;
                Ok((value, gradient, hessian))
            },
            |left, right| Ok((left.0 + right.0, left.1 + right.1, left.2 + right.2)),
        )?;
        Ok(sum.unwrap_or_else(zero))
    }

    /// The log-likelihood of a per-score slope and its gradient.
    fn per_score_gradient(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let slices = block_slices(self, block_states);
        let zero = || (0.0, Array1::zeros(slices.total));
        let sum = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |rows| -> Result<(f64, Array1<f64>), String> {
                let (mut value, mut gradient) = zero();
                self.add_per_score_rows(
                    rows,
                    block_states,
                    &slices,
                    &mut value,
                    &mut gradient,
                    None,
                )?;
                Ok((value, gradient))
            },
            |left, right| Ok((left.0 + right.0, left.1 + right.1)),
        )?;
        Ok(sum.unwrap_or_else(zero))
    }

    /// The score and the observed Hessian of one row's negative log-likelihood in the raw
    /// coefficients.
    pub(crate) fn row_score_hessian(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<(Array1<f64>, Array2<f64>), String> {
        if !self.per_z_slope_active() {
            return self.row_composition(block_states)?.row_score_hessian(row);
        }
        let slices = block_slices(self, block_states);
        let mut value = 0.0;
        let mut gradient = Array1::zeros(slices.total);
        let mut hessian = Array2::zeros((slices.total, slices.total));
        self.add_per_score_rows(
            row..row + 1,
            block_states,
            &slices,
            &mut value,
            &mut gradient,
            Some(&mut hessian),
        )?;
        Ok((-gradient, hessian))
    }
}

pub(crate) fn time_wiggle_basis_ncols(knots: &Array1<f64>, degree: usize) -> Result<usize, String> {
    if knots.is_empty() {
        return Err(SurvivalMarginalSlopeError::InvalidInput {
            reason: "survival-marginal-slope timewiggle requires at least one knot".to_string(),
        }
        .into());
    }
    let probe = 0.5 * (knots[0] + knots[knots.len() - 1]);
    let h0 = Array1::from_vec(vec![probe]);
    Ok(monotone_wiggle_basis_with_derivative_order(h0.view(), knots, degree, 0)?.ncols())
}
