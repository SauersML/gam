//! The log-likelihood, and the joint terms' derivatives in the log frailty scale.

use super::*;

/// The part of a primary vector on the slope primaries, which are all that the frailty scales.
fn slope_part<const P: usize>(vector: &[f64; P]) -> [f64; P] {
    std::array::from_fn(|axis| if axis < PRIMARY_SLOPE { 0.0 } else { vector[axis] })
}

/// The first derivative in `log σ` of one row's value, primary gradient and primary Hessian, or with
/// `second` the second. `rates` are the two derivatives of `log s` in `log σ`.
///
/// The frailty enters a row only as `s·g` on its slope primaries, so in `t = log s` the row is
/// `ℓ(q, eᵗg)` and `∂_t` is the scaling `E = Σ g_a·∂_a` over them. A derivative taken `m` times in a
/// slope primary carries `e^{mt}` as well: there `∂_t = m + E` and `∂_t² = m² + 2m·E + E²`. On any
/// `f`, `E²f = g·∇f + gᵀ∇²f·g`.
fn row_log_sigma_terms<const P: usize, G: SlopeRowGeometry<P>>(
    primaries: &[f64; P],
    inputs: &RigidRowInputs,
    rates: [f64; 2],
    second: bool,
) -> Result<JointTerms, String> {
    let slopes = slope_part(primaries);
    let times = |axis: usize| f64::from(axis >= PRIMARY_SLOPE);
    let along = |vector: &[f64; P]| vector.iter().zip(&slopes).map(|(v, g)| v * g).sum::<f64>();
    let list = |order| rigid_row_derivative::<P, G>(order, primaries, inputs);
    let (_, gradient, hessian) = rigid_row_order2::<P, G>(primaries, inputs)?;
    let third = list(3)?.contract(&slopes).matrix();
    let fourth = if second {
        list(4)?.contract(&slopes).contract(&slopes).matrix()
    } else {
        [[0.0; P]; P]
    };
    let [by_t, by_tt] = if second { [rates[1], rates[0] * rates[0]] } else { [rates[0], 0.0] };
    let derivative = |m: f64, f: f64, once: f64, twice: f64| {
        by_t * (m * f + once) + by_tt * (m * (m * f + 2.0 * once) + once + twice)
    };
    let moved = hessian.map(|row| along(&row));
    Ok((
        derivative(0.0, 0.0, along(&gradient), along(&moved)),
        Array1::from_shape_fn(P, |a| derivative(times(a), gradient[a], moved[a], along(&third[a]))),
        Array2::from_shape_fn((P, P), |(a, b)| {
            derivative(times(a) + times(b), hessian[a][b], third[a][b], fourth[a][b])
        }),
    ))
}

impl SurvivalMarginalSlopeFamily {
    /// The log-likelihood at the given coefficients.
    pub(crate) fn log_likelihood(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        let flex_active = self.effective_flex_active(block_states)?;
        if flex_active {
            self.validate_exact_monotonicity(block_states)?;
            let total = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
                self.n,
                |range| -> Result<f64, String> {
                    let mut ll = 0.0;
                    for row in range {
                        ll -= self.flex_row_value(row, block_states)?;
                    }
                    Ok(ll)
                },
                |left, right| -> Result<f64, String> { Ok(left + right) },
            )
            .map(|opt| opt.unwrap_or(0.0));
            return total;
        }
        // True fast path: a shared slope reads the canonical row program's value
        // in its frame; K>1 on the time-constant frame uses the covariance-aware
        // vector likelihood.
        let probit_scale = self.probit_frailty_scale();
        let score_dim = self.score_dim();
        gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            self.n,
            |range| -> Result<f64, String> {
                let mut ll = 0.0;
                let mut slope_workspace = self.slope_row_workspace()?;
                let value_workspace = if score_dim > 1 {
                    Some(RigidVectorValueWorkspace::new(&self.score_covariance))
                } else {
                    None
                };
                for i in range {
                    if score_dim > 1 && !self.slope_is_follow_up_varying() {
                        let q_geom = self.row_dynamic_q_values(i, block_states)?;
                        ll -= self.row_neglog_rigid_vector_value(
                            i,
                            q_geom,
                            block_states,
                            probit_scale,
                            &mut slope_workspace,
                            value_workspace.as_ref().expect(
                                "vector value workspace is constructed for multi-score rows",
                            ),
                        )?;
                        continue;
                    }
                    // The value the trust region scores a trial on must be the
                    // value of the likelihood whose gradient and Hessian
                    // proposed the step, so it takes the frame dispatch, the
                    // primaries and the row inputs of
                    // `compute_row_primary_gradient_hessian_uncached`. A row
                    // input set built here by hand is a second likelihood: the
                    // time-constant closed form read one slope value and a zero
                    // rate on the follow-up-varying frame (gam#2765), and
                    // `1ᵀΣ1 = 1` where the kernel reads the conditional score
                    // covariance `Var(z | a)` (gam#2766). The trust ratio then
                    // compares two likelihoods: a backtracking trial keeps a
                    // gap from the incumbent that does not shrink with the step,
                    // and the inner solve stalls at its radius floor (gam#2952).
                    let nll = in_slope_frame!(self, P, Frame, {
                        let inputs = rigid_row_inputs(
                            self,
                            block_states,
                            i,
                            "survival marginal-slope value-only row",
                        )?;
                        let primaries =
                            rigid_row_kernel_primaries::<P, Frame>(self, block_states, i)?;
                        rigid_row_value::<P, Frame>(&primaries, &inputs)?
                    });
                    ll -= nll;
                }
                Ok(ll)
            },
            |left, right| -> Result<f64, String> { Ok(left + right) },
        )
        .map(|opt| opt.unwrap_or(0.0))
    }

    /// The first two derivatives in `log σ` of `log s`, `s² = 1/(1 + σ²)`: `−α` and `−2α·s²`, with
    /// `α = σ²·s²`.
    fn log_scale_rates(&self) -> Result<[f64; 2], String> {
        let sigma = self.gaussian_frailty_sd.ok_or_else(|| {
            "survival marginal-slope log-sigma derivatives need a Gaussian-shift frailty".to_string()
        })?;
        let kept = 1.0 / (1.0 + sigma * sigma);
        let share = sigma * sigma * kept;
        Ok([-share, -2.0 * share * kept])
    }

    /// Row `row`'s primaries and scalar inputs in the frame `G`.
    fn log_sigma_row<'a, const P: usize, G: SlopeRowGeometry<P>>(
        &'a self,
        block_states: &[ParameterBlockState],
        row: usize,
    ) -> Result<([f64; P], RigidRowInputs<'a>), String> {
        Ok((
            rigid_row_kernel_primaries::<P, G>(self, block_states, row)?,
            rigid_row_inputs(self, block_states, row, "survival marginal-slope log-sigma terms")?,
        ))
    }

    fn refuse_flex_sigma_derivatives(&self) -> Result<(), String> {
        if self.flex_active() {
            return Err(
                "survival marginal-slope log-sigma hyperderivatives are implemented for the rigid probit marginal-slope kernel; flex score/link kernels still require the analytic cell-tensor sigma path"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// The first derivative of the joint terms in the log frailty scale, or with `second` the
    /// second.
    pub(crate) fn sigma_joint_terms(
        &self,
        block_states: &[ParameterBlockState],
        second: bool,
    ) -> Result<JointTerms, String> {
        self.refuse_flex_sigma_derivatives()?;
        let rates = self.log_scale_rates()?;
        self.row_composition(block_states)?
            .sum_primary_terms(|row, _| {
                in_slope_frame!(self, P, Frame, {
                    let (primaries, inputs) = self.log_sigma_row::<P, Frame>(block_states, row)?;
                    row_log_sigma_terms::<P, Frame>(&primaries, &inputs, rates, second)
                })
            })
    }

    /// The first derivative of the joint Hessian in the log frailty scale, differentiated along a
    /// coefficient direction.
    pub(crate) fn sigma_joint_hessian_drift(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        self.refuse_flex_sigma_derivatives()?;
        let rates = self.log_scale_rates()?;
        self.row_composition(block_states)?
            .sum_primary_drift(d_beta_flat, |row, motion| {
                in_slope_frame!(self, P, Frame, {
                    let (primaries, inputs) = self.log_sigma_row::<P, Frame>(block_states, row)?;
                    let (_, gradient, hessian) =
                        row_log_sigma_terms::<P, Frame>(&primaries, &inputs, rates, false)?;
                    // `(m + E)∇²ℓ` along the motion, which moves the slopes in `E` too.
                    let motion = primary_direction::<P>(motion.view())?;
                    let list = |order| rigid_row_derivative::<P, Frame>(order, &primaries, &inputs);
                    let third = list(3)?;
                    let moved = third.contract(&motion).matrix();
                    let scaled = third.contract(&slope_part(&motion)).matrix();
                    let fourth =
                        list(4)?.contract(&motion).contract(&slope_part(&primaries)).matrix();
                    let times = |axis: usize| f64::from(axis >= PRIMARY_SLOPE);
                    let along = Array2::from_shape_fn((P, P), |(a, b)| {
                        rates[0]
                            * ((times(a) + times(b)) * moved[a][b] + scaled[a][b] + fourth[a][b])
                    });
                    Ok((gradient, hessian, along))
                })
            })
    }
}
